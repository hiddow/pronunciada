# Chivox API measured by us, against Pronunciada

**Audio: Chivox received MP3 (libmp3lame, 64 kbit/s CBR, 16 kHz mono, encoded locally by ffmpeg from the 16 kHz mono PCM16 WAV); Pronunciada and Azure scored the original audio.** Chivox reads inline audio as MP3 whatever is sent (live smoke test 2026-11-23: WAV timed out, MP3 was scored), so MP3 is the only working input; at 64 kbit/s the coding loss is negligible for speech.

- **speechocean762**: 2500 answered, 0 rejected, 0 not sent, of 2500 items selected (125 of 125 speakers answered); versions chivox-eval-1.0.0_0.0.80.2026.6.22.17:51:12_eng.snt.G4.N1.0.13 (2500); received 2026-11-23T18:18:38Z to 2026-11-30T04:55:32Z (UTC).
- **ompal**: 745 answered, 0 rejected, 0 not sent, of 745 items selected (21 of 21 speakers answered); versions chivox-eval-1.0.0_0.0.80.2026.6.22.17:51:12_chn.snt.G4.A2.0.8 (745); received 2026-11-23T18:19:17Z to 2026-11-30T05:13:16Z (UTC).

Ledger (every attempt counted, also failures; per set): session set-up (0 cost): 0 attempts, 0 points booked, HTTP statuses {'200': 2}; speechocean762: 2504 attempts, 2504 points booked, HTTP statuses {'200': 2502}; ompal: 746 attempts, 746 points booked, HTTP statuses {'200': 745, 'network error': 1}

| set | metric | n | Chivox [95% CI] | Pronunciada [95% CI] | Chivox − Pronunciada [95% CI], p | Azure [95% CI] |
|---|---|---|---|---|---|---|
| speechocean762 test | sounds, Pearson | 47369 | — | 0.698 [0.633, 0.745] | — | 0.538 [0.464, 0.601] |
| speechocean762 test | words, Pearson | 15967 | 0.494 [0.413, 0.559] | 0.672 [0.599, 0.724] | -0.178 [-0.223, -0.130], p < 0.001 | 0.589 [0.515, 0.646] |
| speechocean762 test | low words (expert accuracy <= 6), AUC | 15967 | 0.863 [0.842, 0.880] | 0.922 [0.904, 0.936] | -0.059 [-0.076, -0.042], p < 0.001 | 0.899 [0.881, 0.914] |
| speechocean762 test | sentence accuracy, Pearson | 2500 | 0.488 [0.394, 0.563] | 0.794 [0.743, 0.831] | -0.306 [-0.380, -0.242], p < 0.001 | 0.673 [0.614, 0.721] |
| speechocean762 test | sentence total, Pearson | 2500 | 0.655 [0.556, 0.723] | 0.806 [0.758, 0.842] | -0.151 [-0.233, -0.078], p < 0.001 | 0.796 [0.742, 0.833] |
| speechocean762 test | sentence fluency, Pearson | 2500 | 0.638 [0.560, 0.700] | 0.821 [0.768, 0.866] | -0.184 [-0.253, -0.117], p < 0.001 | 0.708 [0.626, 0.762] |
| speechocean762 test | sentence prosodic, Pearson | 2500 | 0.477 [0.396, 0.541] | 0.810 [0.755, 0.856] | -0.333 [-0.404, -0.269], p < 0.001 | 0.827 [0.785, 0.855] |
| speechocean762 test | sentence accuracy vs the vendor's secondary score, Pearson | 2500 | 0.487 [0.390, 0.561] | — | — | — |
| OMPAL test | word_auc[all] primary: any error | 8156 | 0.694 [0.643, 0.744] | 0.862 [0.828, 0.896] | -0.168 [-0.210, -0.134], p < 0.001 | 0.704 [0.654, 0.749] |
| OMPAL test | word_auc[all] (a) tone-only error | 8156 | 0.661 [0.608, 0.717] | 0.856 [0.820, 0.892] | -0.195 [-0.237, -0.158], p < 0.001 | 0.679 [0.618, 0.737] |
| OMPAL test | word_auc[all] (a) tone-only error, diagnostic channel (tone) | 8156 | 0.750 [0.714, 0.787] | 0.858 [0.825, 0.892] | -0.107 [-0.127, -0.092], p < 0.001 | — |
| OMPAL test | word_auc[all] (b) consonant or vowel error | 8156 | 0.853 [0.786, 0.891] | 0.895 [0.858, 0.924] | -0.043 [-0.092, -0.012], p 0.002 | 0.822 [0.732, 0.874] |
| OMPAL test | word_auc[all] (b) consonant or vowel error, diagnostic channel (sounds) | 8156 | 0.852 [0.783, 0.890] | 0.881 [0.841, 0.911] | -0.029 [-0.082, +0.003], p 0.075 | — |
| OMPAL test | word_auc[learners] primary: any error | 7257 | 0.684 [0.631, 0.736] | 0.849 [0.815, 0.885] | -0.165 [-0.203, -0.133], p < 0.001 | 0.678 [0.631, 0.718] |
| OMPAL test | word_auc[learners] (a) tone-only error | 7257 | 0.649 [0.594, 0.708] | 0.841 [0.804, 0.880] | -0.192 [-0.231, -0.159], p < 0.001 | 0.651 [0.592, 0.703] |
| OMPAL test | word_auc[learners] (b) consonant or vowel error | 7257 | 0.848 [0.782, 0.888] | 0.885 [0.845, 0.917] | -0.037 [-0.083, -0.009], p 0.008 | 0.806 [0.709, 0.861] |
| OMPAL test | hit[primary: any error] FA on native correct units 5 % | 1220 | 0.177 [0.037, 0.600] | 0.820 [0.784, 0.890] | -0.643 [-0.780, -0.285], p 0.001 | 0.674 [0.534, 0.768] |
| OMPAL test | hit[primary: any error] FA on native correct units 10 % | 1220 | 0.349 [0.150, 0.669] | 0.888 [0.837, 0.936] | -0.539 [-0.707, -0.262], p 0.001 | 0.742 [0.635, 0.819] |
| OMPAL test | hit[(a) tone-only error] FA on native correct units 5 % | 1008 | 0.101 [0.008, 0.546] | 0.812 [0.774, 0.887] | -0.710 [-0.810, -0.334], p 0.001 | 0.641 [0.488, 0.752] |
| OMPAL test | hit[(a) tone-only error] FA on native correct units 10 % | 1008 | 0.274 [0.081, 0.619] | 0.884 [0.830, 0.937] | -0.610 [-0.770, -0.311], p 0.001 | 0.715 [0.590, 0.806] |
| OMPAL test | hit[(b) consonant or vowel error] FA on native correct units 5 % | 212 | 0.538 [0.182, 0.871] | 0.858 [0.777, 0.918] | -0.321 [-0.663, -0.035], p 0.002 | 0.835 [0.645, 0.929] |
| OMPAL test | hit[(b) consonant or vowel error] FA on native correct units 10 % | 212 | 0.705 [0.450, 0.909] | 0.906 [0.831, 0.950] | -0.201 [-0.404, -0.031], p 0.003 | 0.870 [0.735, 0.945] |
| OMPAL test | hit[primary: any error] FA on learner correct units 5 % | 1220 | 0.157 [0.097, 0.216] | 0.300 [0.232, 0.418] | -0.143 [-0.275, -0.076], p < 0.001 | 0.137 [0.098, 0.189] |
| OMPAL test | hit[primary: any error] FA on learner correct units 10 % | 1220 | 0.229 [0.174, 0.306] | 0.484 [0.418, 0.613] | -0.255 [-0.350, -0.171], p < 0.001 | 0.238 [0.189, 0.328] |
| OMPAL test | hit[(a) tone-only error] FA on learner correct units 5 % | 1008 | 0.088 [0.048, 0.114] | 0.259 [0.193, 0.381] | -0.171 [-0.312, -0.118], p < 0.001 | 0.081 [0.053, 0.122] |
| OMPAL test | hit[(a) tone-only error] FA on learner correct units 10 % | 1008 | 0.147 [0.114, 0.217] | 0.452 [0.376, 0.599] | -0.305 [-0.402, -0.223], p < 0.001 | 0.173 [0.127, 0.273] |
| OMPAL test | hit[(b) consonant or vowel error] FA on learner correct units 5 % | 212 | 0.486 [0.310, 0.593] | 0.495 [0.361, 0.640] | -0.009 [-0.160, +0.107], p 0.829 | 0.404 [0.253, 0.515] |
| OMPAL test | hit[(b) consonant or vowel error] FA on learner correct units 10 % | 212 | 0.618 [0.452, 0.717] | 0.632 [0.519, 0.741] | -0.014 [-0.136, +0.054], p 0.544 | 0.546 [0.359, 0.659] |
| OMPAL test | sentence[learners] accuracy pearson | 663 | 0.424 [0.198, 0.575] | 0.634 [0.455, 0.744] | -0.210 [-0.320, -0.097], p < 0.001 | 0.363 [0.171, 0.480] |
| OMPAL test | sentence[learners] accuracy spearman | 663 | 0.443 [0.172, 0.619] | 0.638 [0.442, 0.762] | -0.195 [-0.322, -0.092], p < 0.001 | 0.424 [0.199, 0.562] |
| OMPAL test | sentence[learners] fluency pearson | 663 | 0.636 [0.548, 0.712] | 0.594 [0.487, 0.680] | +0.042 [-0.034, +0.139], p 0.335 | 0.343 [0.196, 0.455] |
| OMPAL test | sentence[learners] fluency spearman | 663 | 0.631 [0.531, 0.724] | 0.605 [0.506, 0.699] | +0.026 [-0.058, +0.119], p 0.624 | 0.373 [0.230, 0.504] |
| OMPAL test | sentence[learners] prosody pearson | 663 | 0.385 [0.241, 0.509] | 0.531 [0.341, 0.676] | -0.146 [-0.251, -0.035], p 0.006 | 0.189 [0.024, 0.321] |
| OMPAL test | sentence[learners] prosody spearman | 663 | 0.353 [0.191, 0.508] | 0.485 [0.305, 0.655] | -0.133 [-0.235, -0.057], p < 0.001 | 0.183 [0.028, 0.345] |
| OMPAL test | sentence[learners] accuracy, secondary pearson | 663 | 0.442 [0.211, 0.594] | 0.349 [0.147, 0.430] | +0.093 [-0.074, +0.283], p 0.298 | 0.205 [0.019, 0.306] |
| OMPAL test | sentence[learners] accuracy, secondary spearman | 663 | 0.461 [0.177, 0.638] | 0.371 [0.192, 0.483] | +0.090 [-0.085, +0.239], p 0.370 | 0.189 [0.020, 0.318] |

Intervals: 10,000 resamples of speakers with replacement (hit rates: 2,000), every system on the same resamples; p two-sided, paired. Only the items the vendor answered are compared; the Azure column comes from cached responses on the same items. Field mapping and assumptions: results/chivox_harness.md.
