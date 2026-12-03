# A4 mechanistic localization: representation drift under irrelevant attachments (a4_discovery)

1920 attached records from 60 base pairs. Relative drift = ||state(attached) - state(base)|| / ||state(base)|| on the original vertices; mean over records and seeds, by attachment size. 'flip AUROC' = how well the final-stage drift of a component predicts that the prediction flips.


## MPNN (exp3C)

| component | stage | a=8 | a=16 | a=32 | a=64 |
|---|---|---|---|---|---|
| candidate pair | head | 0.161 | 0.171 | 0.178 | 0.179 |
| core nodes | 1 | 0.085 | 0.088 | 0.088 | 0.093 |
| core nodes | 2 | 0.234 | 0.237 | 0.238 | 0.243 |
| core nodes | 3 | 0.330 | 0.338 | 0.343 | 0.347 |
| core nodes | 4 | 0.387 | 0.398 | 0.410 | 0.410 |
| pool | head | 0.553 | 1.088 | 2.177 | 4.366 |

prediction flip rate 0.216; flip AUROC: candidate pair 0.59, pool 0.70

## GIN (exp3D)

| component | stage | a=8 | a=16 | a=32 | a=64 |
|---|---|---|---|---|---|
| candidate pair | head | 0.274 | 0.299 | 0.302 | 0.304 |
| core nodes | 1 | 0.231 | 0.248 | 0.262 | 0.277 |
| core nodes | 2 | 0.312 | 0.325 | 0.333 | 0.345 |
| core nodes | 3 | 0.393 | 0.415 | 0.432 | 0.441 |
| core nodes | 4 | 0.375 | 0.394 | 0.413 | 0.425 |
| pool | head | 0.688 | 1.398 | 2.876 | 5.872 |

prediction flip rate 0.160; flip AUROC: candidate pair 0.55, pool 0.61

## pair-state (A')

| component | stage | a=8 | a=16 | a=32 | a=64 |
|---|---|---|---|---|---|
| core block | 1 | 0.226 | 0.353 | 0.480 | 0.580 |
| core block | 2 | 0.261 | 0.420 | 0.620 | 0.800 |
| core block | 3 | 0.332 | 0.519 | 0.722 | 0.896 |
| core block | 4 | 0.357 | 0.553 | 0.790 | 0.964 |
| core block | 5 | 0.376 | 0.574 | 0.834 | 1.007 |
| core block | 6 | 0.389 | 0.588 | 0.870 | 1.050 |
| core block | 7 | 0.393 | 0.596 | 0.891 | 1.067 |
| core block | 8 | 0.386 | 0.593 | 0.904 | 1.085 |
| core block | 9 | 0.385 | 0.597 | 0.912 | 1.089 |
| core block | 10 | 0.387 | 0.597 | 0.921 | 1.100 |
| core block | 11 | 0.367 | 0.570 | 0.867 | 1.066 |
| core block | 12 | 0.368 | 0.570 | 0.876 | 1.075 |
| z_uv | 1 | 0.149 | 0.217 | 0.281 | 0.329 |
| z_uv | 2 | 0.197 | 0.313 | 0.460 | 0.587 |
| z_uv | 3 | 0.294 | 0.457 | 0.629 | 0.746 |
| z_uv | 4 | 0.357 | 0.555 | 0.767 | 0.891 |
| z_uv | 5 | 0.402 | 0.611 | 0.848 | 0.960 |
| z_uv | 6 | 0.421 | 0.635 | 0.899 | 1.015 |
| z_uv | 7 | 0.420 | 0.640 | 0.933 | 1.043 |
| z_uv | 8 | 0.410 | 0.629 | 0.946 | 1.065 |
| z_uv | 9 | 0.402 | 0.622 | 0.958 | 1.077 |
| z_uv | 10 | 0.398 | 0.617 | 0.965 | 1.090 |
| z_uv | 11 | 0.385 | 0.579 | 0.905 | 1.035 |
| z_uv | 12 | 0.383 | 0.577 | 0.908 | 1.039 |

prediction flip rate 0.242; flip AUROC: z_uv 0.98, core block 0.80

## pair-state + padding (F)

| component | stage | a=8 | a=16 | a=32 | a=64 |
|---|---|---|---|---|---|
| core block | 1 | 0.197 | 0.323 | 0.468 | 0.597 |
| core block | 2 | 0.171 | 0.267 | 0.398 | 0.565 |
| core block | 3 | 0.175 | 0.274 | 0.412 | 0.584 |
| core block | 4 | 0.189 | 0.297 | 0.433 | 0.624 |
| core block | 5 | 0.187 | 0.295 | 0.442 | 0.642 |
| core block | 6 | 0.189 | 0.296 | 0.439 | 0.641 |
| core block | 7 | 0.182 | 0.284 | 0.430 | 0.634 |
| core block | 8 | 0.186 | 0.285 | 0.423 | 0.630 |
| core block | 9 | 0.181 | 0.279 | 0.418 | 0.626 |
| core block | 10 | 0.183 | 0.280 | 0.415 | 0.628 |
| z_uv | 1 | 0.183 | 0.284 | 0.390 | 0.474 |
| z_uv | 2 | 0.179 | 0.265 | 0.363 | 0.491 |
| z_uv | 3 | 0.179 | 0.269 | 0.386 | 0.518 |
| z_uv | 4 | 0.186 | 0.285 | 0.405 | 0.552 |
| z_uv | 5 | 0.183 | 0.289 | 0.425 | 0.600 |
| z_uv | 6 | 0.178 | 0.282 | 0.420 | 0.607 |
| z_uv | 7 | 0.173 | 0.277 | 0.419 | 0.609 |
| z_uv | 8 | 0.172 | 0.273 | 0.406 | 0.603 |
| z_uv | 9 | 0.174 | 0.275 | 0.404 | 0.604 |
| z_uv | 10 | 0.179 | 0.279 | 0.403 | 0.606 |

prediction flip rate 0.041; flip AUROC: z_uv 0.88, core block 0.77
