# A4 mechanistic localization: representation drift under irrelevant attachments (a4_confirm)

1920 attached records from 60 base pairs. Relative drift = ||state(attached) - state(base)|| / ||state(base)|| on the original vertices; mean over records and seeds, by attachment size. 'flip AUROC' = how well the final-stage drift of a component predicts that the prediction flips.


## MPNN (exp3C)

| component | stage | a=8 | a=16 | a=32 | a=64 |
|---|---|---|---|---|---|
| candidate pair | head | 0.156 | 0.160 | 0.166 | 0.168 |
| core nodes | 1 | 0.077 | 0.083 | 0.084 | 0.090 |
| core nodes | 2 | 0.219 | 0.228 | 0.229 | 0.243 |
| core nodes | 3 | 0.315 | 0.326 | 0.328 | 0.343 |
| core nodes | 4 | 0.372 | 0.380 | 0.383 | 0.402 |
| pool | head | 0.506 | 1.000 | 1.998 | 4.008 |

prediction flip rate 0.248; flip AUROC: candidate pair 0.55, pool 0.65

## GIN (exp3D)

| component | stage | a=8 | a=16 | a=32 | a=64 |
|---|---|---|---|---|---|
| candidate pair | head | 0.264 | 0.271 | 0.281 | 0.277 |
| core nodes | 1 | 0.223 | 0.242 | 0.259 | 0.268 |
| core nodes | 2 | 0.302 | 0.319 | 0.328 | 0.336 |
| core nodes | 3 | 0.380 | 0.405 | 0.419 | 0.431 |
| core nodes | 4 | 0.360 | 0.378 | 0.398 | 0.407 |
| pool | head | 0.639 | 1.300 | 2.669 | 5.447 |

prediction flip rate 0.202; flip AUROC: candidate pair 0.51, pool 0.57

## pair-state (A')

| component | stage | a=8 | a=16 | a=32 | a=64 |
|---|---|---|---|---|---|
| core block | 1 | 0.205 | 0.321 | 0.441 | 0.537 |
| core block | 2 | 0.246 | 0.399 | 0.588 | 0.757 |
| core block | 3 | 0.311 | 0.487 | 0.682 | 0.852 |
| core block | 4 | 0.338 | 0.524 | 0.744 | 0.918 |
| core block | 5 | 0.362 | 0.555 | 0.794 | 0.966 |
| core block | 6 | 0.378 | 0.576 | 0.834 | 1.010 |
| core block | 7 | 0.390 | 0.594 | 0.860 | 1.032 |
| core block | 8 | 0.402 | 0.605 | 0.881 | 1.057 |
| core block | 9 | 0.414 | 0.621 | 0.897 | 1.068 |
| core block | 10 | 0.425 | 0.632 | 0.912 | 1.085 |
| core block | 11 | 0.410 | 0.615 | 0.870 | 1.056 |
| core block | 12 | 0.412 | 0.617 | 0.879 | 1.066 |
| z_uv | 1 | 0.120 | 0.177 | 0.228 | 0.268 |
| z_uv | 2 | 0.183 | 0.292 | 0.414 | 0.519 |
| z_uv | 3 | 0.269 | 0.416 | 0.567 | 0.669 |
| z_uv | 4 | 0.330 | 0.508 | 0.697 | 0.811 |
| z_uv | 5 | 0.383 | 0.572 | 0.781 | 0.885 |
| z_uv | 6 | 0.405 | 0.606 | 0.834 | 0.940 |
| z_uv | 7 | 0.411 | 0.624 | 0.873 | 0.977 |
| z_uv | 8 | 0.415 | 0.628 | 0.896 | 1.006 |
| z_uv | 9 | 0.414 | 0.633 | 0.917 | 1.027 |
| z_uv | 10 | 0.424 | 0.639 | 0.934 | 1.049 |
| z_uv | 11 | 0.401 | 0.600 | 0.872 | 0.994 |
| z_uv | 12 | 0.404 | 0.601 | 0.877 | 1.000 |

prediction flip rate 0.265; flip AUROC: z_uv 0.96, core block 0.79

## pair-state + padding (F)

| component | stage | a=8 | a=16 | a=32 | a=64 |
|---|---|---|---|---|---|
| core block | 1 | 0.182 | 0.300 | 0.438 | 0.562 |
| core block | 2 | 0.160 | 0.252 | 0.382 | 0.545 |
| core block | 3 | 0.163 | 0.259 | 0.393 | 0.560 |
| core block | 4 | 0.176 | 0.279 | 0.415 | 0.598 |
| core block | 5 | 0.177 | 0.282 | 0.427 | 0.622 |
| core block | 6 | 0.182 | 0.288 | 0.431 | 0.631 |
| core block | 7 | 0.179 | 0.285 | 0.432 | 0.636 |
| core block | 8 | 0.187 | 0.293 | 0.436 | 0.644 |
| core block | 9 | 0.183 | 0.292 | 0.441 | 0.649 |
| core block | 10 | 0.190 | 0.294 | 0.442 | 0.655 |
| z_uv | 1 | 0.165 | 0.255 | 0.346 | 0.418 |
| z_uv | 2 | 0.164 | 0.243 | 0.337 | 0.467 |
| z_uv | 3 | 0.163 | 0.252 | 0.360 | 0.480 |
| z_uv | 4 | 0.175 | 0.270 | 0.382 | 0.516 |
| z_uv | 5 | 0.179 | 0.278 | 0.408 | 0.561 |
| z_uv | 6 | 0.179 | 0.282 | 0.419 | 0.585 |
| z_uv | 7 | 0.169 | 0.273 | 0.416 | 0.602 |
| z_uv | 8 | 0.163 | 0.262 | 0.403 | 0.605 |
| z_uv | 9 | 0.166 | 0.264 | 0.397 | 0.609 |
| z_uv | 10 | 0.171 | 0.270 | 0.398 | 0.612 |

prediction flip rate 0.057; flip AUROC: z_uv 0.88, core block 0.80
