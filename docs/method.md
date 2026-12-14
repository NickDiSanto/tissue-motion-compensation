# Method and coordinate conventions

![Illustrated report pipeline from stereo input to metric reference, pose estimation, targets and offset-preserving feedback](../assets/research/methodology.png)

The recomposed report figure describes one-time stereo or RGB-D initialization, ongoing tracking, and the downstream software interfaces. Dashed connections show the intended command and measured-feedback paths. The numerical controller
evaluation uses simulated feedback. The physical demonstration consisted of
operator-triggered discrete repositioning.

## Metric reference

Stereo uses left/right calibration with metre-valued extrinsics. Rectification aligns corresponding rows, and disparity with the calibrated reprojection matrix $Q$ yields points in the rectified left optical frame. Runtime capture requires a still window. The first image provides the reference appearance and mask, while the averaged pairs support sparse subpixel disparity and reference surface fitting. Depth holes remain invalid where the surface has insufficient support. The included phantom mask uses a calibrated colour range and connected-component filtering. A different surface or lighting setup needs separately validated segmentation.

RGB-D starts from colour camera intrinsics and native depth. Depth in another camera grid is transformed to colour coordinates with calibrated extrinsics and occlusion-aware projection. Stillness, coverage, uncertainty, depth range, and temporal consistency determine reference acceptance. The organized array stores one XYZ value per raw colour pixel. The runtime checks calibration identity and reprojection before using it and keeps the source calibration attached to the reference.

[Physical reference reconstruction and RGB-D capture](demonstrations.md#metric-reconstruction) show the actual intermediate outputs.

## Correspondence and rigid pose

The reference stores appearance features and their metric 3D samples. At a pose update, ALIKED supplies local features and LightGlue matches the current view to the fixed reference. Optical-flow tracks reuse 3D reference identities. The shared solver balances the spatial distribution of correspondences and fits $T_{\mathrm{now}\leftarrow\mathrm{ref}} = [R,t]$ using robust PnP. Inliers, spread, pose plausibility, and conditional target uncertainty inform acceptance. The conditional estimate uses distinct landmarks and groups correlated reference-depth errors by their current-image cells as a spatial approximation. It assumes calibration and a reference noise model, so it is a pose acceptance diagnostic. Loss can produce invalid frames while the original reference remains available for recovery. The conventional fallback uses classical reference matching, flow and the configured keyframe policy.

![Metric reference in millimetres and corresponding numbered ALIKED features in the saved reference and current images](../assets/research/learned-geometry.jpg)

The 227 plotted matches from physical stereo frame 995 have valid reference depth and an observed position within 2 px of the projection under the saved pose. Numbered points identify the same landmarks in both images. The green outline shows the pose-propagated reference, and the white dashed outline shows its original position. The 2 px screen applies to this visualization. The estimator uses its own robust inlier and acceptance checks. The stereo depth scale is provisional.

Each target remains attached to its reference coordinate $p_i$. Its current position is $Rp_i+t$, and its displacement is $Rp_i+t-p_i$. Translation alone cannot represent target motion during rotation. The bridge converts stereo estimates back to the original left optical axes via $R_1^\mathsf{T}$, or keeps monocular optical axes for RGB-D. It carries acquisition time, reference/arming identity, validity, and positions in metres. Calibration changes and reference resets require target re-establishment. Configured target pixels use the full-resolution rectified image. The runtime checks those bounds, applies the half-pixel scale conversion and requires valid depth within six working-image pixels.

## Compensation

For target $p_C$, the registered base-frame point is $p_B = T_{B\leftarrow C}p_C$ in homogeneous coordinates. At initialization the controller stores the offset $d = x_{\mathrm{tool},B,0} - p_{B,0}$. The desired tool position is $x_d(t_j)=p_B(t_j)+d$.

During uninterrupted FOLLOW, [`Supervisor.step`](../src/liver_tracking/control/core.py) updates the previous commanded Cartesian setpoint $s_{j-1}$. On the first FOLLOW tick, including after recovery, it starts from the measured tool position. For $e_j=x_d(t_j)-s_{j-1}$ with $\lVert e_j\rVert>0$, the candidate is

$$
\tilde{s}_j = s_{j-1}+\alpha_j e_j,\qquad
\alpha_j=\min\left(K_p\Delta t,\frac{v_{\max}\Delta t}{\lVert e_j\rVert},
\frac{s_{\max}}{\lVert e_j\rVert},1\right).
$$

The gain, speed and step limits bound the increment, and the final term prevents overshoot along the update direction. Zero error gives a zero increment. The command is the projection of $\tilde{s}_j$ onto the permitted lead ball centered at the measured tool. If the previous setpoint falls outside that ball beyond numerical tolerance, the supervisor enters HOLD and issues no setpoint. While the previous setpoint is inside the ball, projection cannot increase the step from it. The tool, target and desired position also pass workspace checks.

HOLD clears the previous setpoint. Invalid or stale input also clears the recovery window. Recovery requires distinct, sufficiently stable valid target observations, and stabilized mode continues checking their spread during FOLLOW. Identity changes and other latched FAULTs require intervention. These rules describe the controller evaluated in numerical trials. Continuous physical following remains unverified.

ROS transports observations and feedback. AMBF and KUKA adapters have separate state and execution boundaries. The KUKA diagnostic is observational. Hand-eye and camera-to-base fits need independent validation in the actual hardware geometry.

[Evaluation conventions](evaluation.md) · [Platform interfaces](platforms.md)
