// Runs the Ripple Detector plugin's own detection code (ripple-detector/Source/DetectionMethods, which is
// free of JUCE) on a float32 file, block by block, the way RippleDetector::process / processRipples does
// (without movement), and prints one CSV row per onset after calibration. tests/test_plugin_parity.py
// compiles it against a ripple-detector checkout and compares the rows with replay.plugin_sim.
//
//   plugin_harness detect key=value ... ripple=<f32 file> [noise=<f32 file>]
//   plugin_harness acc fs=100 window_ms=500 scale=1 axes=3 acc=<f32 file, sample-major>
//
// Keys for detect: method fs block onset offset time_thresh refr rms smooth hilbert_ms max_dur adaptive tau
//                  filter (0 off, 1 notch, 2 band+notch) lo hi order notches (comma list) noise_std noise_mode
//                  (0 veto, 1 subtract, 2 both) calib_s
#include "DetectionMethods/AccelerometerVeto.h"
#include "DetectionMethods/CausalFilter.h"
#include "DetectionMethods/EnvelopeMethod.h"
#include "DetectionMethods/HilbertMethod.h"
#include "DetectionMethods/NoiseVeto.h"
#include "DetectionMethods/RmsWindowMethod.h"
#include "DetectionMethods/TkeoMethod.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

static std::vector<float> readF32 (const std::string& path)
{
    std::vector<float> v;
    FILE* f = std::fopen (path.c_str(), "rb");
    if (! f)
    {
        std::fprintf (stderr, "cannot open %s\n", path.c_str());
        std::exit (2);
    }
    float buf[4096];
    size_t n;
    while ((n = std::fread (buf, sizeof (float), 4096, f)) > 0)
        v.insert (v.end(), buf, buf + n);
    std::fclose (f);
    return v;
}

static std::unique_ptr<DetectionMethod> make (const std::string& name)
{
    if (name == "Envelope")
        return std::make_unique<EnvelopeMethod>();
    if (name == "TKEO")
        return std::make_unique<TkeoMethod>();
    if (name == "Hilbert")
        return std::make_unique<HilbertMethod>();
    return std::make_unique<RmsWindowMethod>();
}

int main (int argc, char** argv)
{
    if (argc < 2)
        return 2;
    std::map<std::string, std::string> kv;
    for (int i = 2; i < argc; i++)
    {
        std::string a = argv[i];
        auto eq = a.find ('=');
        if (eq != std::string::npos)
            kv[a.substr (0, eq)] = a.substr (eq + 1);
    }
    auto num = [&] (const char* k, double d) { return kv.count (k) ? std::atof (kv[k].c_str()) : d; };

    if (std::string (argv[1]) == "acc")
    {
        AccelerometerVeto::Settings s;
        s.sampleRate = num ("fs", 100);
        s.windowMs = num ("window_ms", 500);
        s.scale = num ("scale", 1);
        s.threshold = num ("threshold", 1.2);
        AccelerometerVeto veto;
        veto.configure (s);
        const int axes = (int) num ("axes", 3);
        std::vector<float> data = readF32 (kv["acc"]);
        const int n = (int) data.size() / axes;
        std::vector<std::vector<float>> cols (axes, std::vector<float> (1));
        std::vector<const float*> ptr (axes);
        for (int i = 0; i < n; i++)
        {
            for (int a = 0; a < axes; a++)
            {
                cols[a][0] = data[(size_t) i * axes + a];
                ptr[a] = cols[a].data();
            }
            std::printf ("%.9g\n", veto.process (ptr.data(), axes, 1));
        }
        return 0;
    }

    DetectionParams p;
    p.sampleRate = (float) num ("fs", 30000);
    p.onsetSds = (float) num ("onset", 5);
    p.offsetSds = (float) num ("offset", 2);
    p.minDurationMs = (int) num ("time_thresh", 10);
    p.refractoryMs = (int) num ("refr", 140);
    p.rmsSamples = (int) num ("rms", 128);
    p.smoothingMs = (float) num ("smooth", 5);
    p.hilbertMs = num ("hilbert_ms", 0);
    p.maxDurationMs = (int) num ("max_dur", 0);
    p.adaptiveBaseline = num ("adaptive", 0) != 0;
    p.adaptTauSeconds = num ("tau", 60);
    const std::string methodName = kv.count ("method") ? kv["method"] : "RMS";
    const int block = (int) num ("block", 1024);
    const int filterMode = (int) num ("filter", 0);
    const int noiseMode = (int) num ("noise_mode", 0);
    const double noiseSds = num ("noise_std", 2);

    RippleBandFilter::Settings fs;
    fs.bandpass = filterMode == 2;
    fs.lowHz = (float) num ("lo", 150);
    fs.highHz = (float) num ("hi", 250);
    fs.order = (int) num ("order", 2);
    fs.notchHz.clear();
    if (filterMode > 0 && kv.count ("notches"))
    {
        std::stringstream ss (kv["notches"]);
        std::string tok;
        while (std::getline (ss, tok, ','))
            if (! tok.empty() && std::atof (tok.c_str()) > 0)
                fs.notchHz.push_back (std::atof (tok.c_str()));
    }
    RippleBandFilter rippleFilter, noiseFilter;
    rippleFilter.configure (fs, p.sampleRate);
    noiseFilter.configure (fs, p.sampleRate);

    std::vector<float> ripple = readF32 (kv["ripple"]);
    std::vector<float> noise;
    const bool haveNoise = kv.count ("noise") > 0;
    if (haveNoise)
        noise = readF32 (kv["noise"]);
    const bool subtracts = haveNoise && (noiseMode == 1 || noiseMode == 2);
    const bool vetoes = haveNoise && (noiseMode == 0 || noiseMode == 2);

    auto method = make (methodName);
    method->setParams (p);
    method->reset();
    NoiseVeto noiseVeto (make (methodName));
    noiseVeto.setParams (p, noiseSds);
    noiseVeto.reset();

    const int calibrationPoints = (int) (p.sampleRate * num ("calib_s", 20));
    int pointsProcessed = 0;
    bool calibrating = true;
    const int n = (int) ripple.size();
    std::vector<float> work (block), nwork (block), feat (block), nfeat (block);
    std::vector<DetectionEvent> events;
    bool high = false;

    std::printf ("sample,fired,noisy,ripple_z,noise_z,calib_end,mean,sd\n");
    int calibEnd = -1;
    for (int b0 = 0; b0 < n; b0 += block)
    {
        const int m = std::min (block, n - b0);
        const float* signal = ripple.data() + b0;
        if (subtracts)
        {
            for (int i = 0; i < m; i++)
                work[i] = ripple[b0 + i] - noise[b0 + i];
            signal = work.data();
        }
        if (rippleFilter.isActive())
        {
            rippleFilter.process (signal, work.data(), m);
            signal = work.data();
        }
        const float* noiseData = nullptr;
        if (vetoes)
        {
            noiseData = noise.data() + b0;
            if (noiseFilter.isActive())
            {
                noiseFilter.process (noiseData, nwork.data(), m);
                noiseData = nwork.data();
            }
        }

        if (calibrating)
        {
            method->calibrate (signal, m, feat.data());
            if (noiseData)
                noiseVeto.calibrate (noiseData, m, nfeat.data());
            pointsProcessed += m;
            if (pointsProcessed >= calibrationPoints)
            {
                calibrating = false;
                method->finishCalibration();
                noiseVeto.finishCalibration();
                calibEnd = b0 + m;
            }
            continue;
        }

        events.clear();
        method->process (signal, m, events, feat.data());
        if (noiseData)
            noiseVeto.process (noiseData, m, nfeat.data());
        for (const auto& ev : events)
        {
            if (ev.state && ! high)
            {
                const bool noisy = noiseData && noiseVeto.vetoes (ev.sampleIndex);
                const double sd = method->getBaselineStd();
                const double z = sd > 0 ? (feat[ev.sampleIndex] - method->getBaselineMean()) / sd : 0.0;
                double nz = 0.0;
                if (noiseData)
                {
                    const double nsd = noiseVeto.getMethod().getBaselineStd();
                    nz = nsd > 0 ? (nfeat[ev.sampleIndex] - noiseVeto.getMethod().getBaselineMean()) / nsd : 0.0;
                }
                std::printf ("%d,%d,%d,%.9g,%.9g,%d,%.12g,%.12g\n", b0 + ev.sampleIndex, noisy ? 0 : 1, noisy ? 1 : 0, z, nz,
                             calibEnd, method->getBaselineMean(), method->getBaselineStd());
                if (! noisy)
                    high = true;
            }
            else if (! ev.state && high)
            {
                high = false;
            }
        }
    }
    return 0;
}
