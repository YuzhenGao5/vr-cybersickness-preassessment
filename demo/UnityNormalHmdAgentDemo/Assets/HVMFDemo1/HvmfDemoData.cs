using System;

namespace HvmfDemo1
{
    [Serializable] public sealed class ClipCatalog { public string schemaVersion,defaultClipId; public ClipEntry[] clips; }
    [Serializable] public sealed class ClipEntry
    {
        public string clipId, title, modelVersion, path,controlPlanId;
        public bool hasFailure;
        public int seed, member;
    }
    [Serializable] public sealed class MotionClip
    {
        public string schemaVersion, clipId, title, modelVersion, provenance, translationMode;
        public string sourceUnits, executionMode, aliasOf, derivativeSemantics;
        public string planSemantics;
        public ControlPlan controlPlan;
        public int seed, member, headSeed;
        public double sampleDtSeconds, unitsPerL, durationSeconds;
        public MotionKnot[] knots;
        public MotionTask[] tasks;
        public MotionUpdate[] updates;
    }
    [Serializable] public sealed class MotionKnot
    {
        public double t, x, z, speed, ax, az, jerk, dx, dz, vx, vz, jx, jz, acceleration,chordSpeed3,pathSpeed3;
        public int taskIndex;
        public string status;
        public bool constraintReleased, isInitialState;
        // Explicit availability is required by the privacy-safe sharing export.
        // JsonUtility null numeric placeholders are never observations.
        public bool incrementAvailable,velocityAvailable,accelerationAvailable,jerkAvailable,chordSpeed3Available,pathSpeed3Available;
    }
    [Serializable] public sealed class MotionTask
    {
        public string taskId, result, description,phaseLabel;
        public double startTime, deadlineTime, endTime, targetX, targetZ, speedLow, speedHigh, endpointError;
        public bool hasSpatialTarget, hasSpeedTarget, spatialSuccess, velocitySuccess, jointSuccess,hasSpatialResult,hasSpeedResult,hasPlannedDirection;
        public double plannedDirectionX,plannedDirectionZ,terminalPathCap;
    }
    [Serializable] public sealed class ControlPlan
    {
        public string planId,title,source,coordinateFrame,speedSemantics,planSha256,createdUtc,selection;
        public double[] initialPosition;
    }
    [Serializable] public sealed class MotionUpdate { public double time,targetX,targetZ,speedLow,speedHigh,deadlineTime; public string taskId, description; }
    [Serializable] public sealed class FrameRecord
    {
        public string clip_id, task_id, status, playback_mode, view,motion_mode,task_state_semantics,view_heading_policy,view_heading_source;
        public int frame_index, sample_index, head_sample_index, seek_epoch;
        public double model_time, wall_time, alpha, head_alpha, expected_x, expected_z,model_expected_x,model_expected_z;
        public float root_x, root_y, root_z, camera_x, camera_y, camera_z;
        public float head_qx, head_qy, head_qz, head_qw, camera_qx, camera_qy, camera_qz, camera_qw;
        public float simulated_head_qx,simulated_head_qy,simulated_head_qz,simulated_head_qw;
        public double fixed_view_yaw_degrees,signed_view_forward_speed,signed_view_right_speed;
        public float fixed_view_qx,fixed_view_qy,fixed_view_qz,fixed_view_qw;
        public bool paused, constraint_released,translation_enabled,simulated_head_rotation_enabled,real_device_tracking,startup_warmup;
        public string current_request_task_id,current_request_status,current_request_phase;
        public string base_heading_policy,heading_config_sha256,heading_hold_reason,ui_mode,heading_algorithm_version;
        public string base_heading_effective_policy,base_heading_override;
        public bool heading_input_valid,heading_held;
        public bool incrementAvailable,velocityAvailable,accelerationAvailable,jerkAvailable,chordSpeed3Available,pathSpeed3Available;
        public double applied_base_yaw_degrees,follow_candidate_yaw_degrees,heading_target_yaw_degrees,heading_input_vx,heading_input_vz,heading_input_speed,heading_input_time;
        public float heading_angular_velocity,base_qx,base_qy,base_qz,base_qw;
        public int heading_source_index;
        public bool current_request_has_spatial_target,current_request_has_speed_target;
        public double current_request_target_x,current_request_target_z,current_request_speed_low,current_request_speed_high,current_request_deadline;
    }
    [Serializable] public sealed class HeadRecord
    {
        public int index;
        public double native_time;
        public float ignored_root_right, ignored_root_forward, ignored_root_yaw_rate;
        public float ignored_head_x, ignored_head_y, ignored_head_z;
        public float rx, ry, rz, qx, qy, qz, qw;
    }
    [Serializable] public sealed class RunMetadata
    {
        public string schemaVersion="hvmf-demo1-unity-run-1", clipId, clipSha256, clipSourcePath;
        public string modelVersion, translationExecutionMode, playbackMode, sourceUnits;
        public string headModelSha256, headSourceModelSha256, headCombination, renderInterpolation;
        public string unityVersion, graphicsDevice, operatingSystem, startedUtc;
        public string motion_mode,headSource="simulated_legacy_model",task_state_semantics;
        public string view_heading_policy,view_heading_source;
        public string base_heading_policy,heading_config_json,heading_config_sha256,ui_mode,heading_algorithm_version;
        public string base_heading_effective_policy,base_heading_override;
        public string fixed_view_fields_semantics="Fixed world+Z reference only; applied dynamic base rotation is separately logged.";
        public string heading_composition="Camera.worldQuaternion = BaseHeading.yawQuaternion * ExtraHead.localQuaternion; Root remains identity.";
        public string heading_startup="First0.3s holds world+Z; adapter intentionally does not consume initialHistory, only already displayed native positions.";
        public string environment_cues="Static low-contrast world grid:1scene-unit spacing;2/5unit rulers; no colliders; no movement correction.";
        public string derivative_availability="Source knot flags govern observations. Private history-dependent values are absent; null placeholders are not zero measurements. Render derivatives remain separate.";
        public float vertical_fov_degrees=75;
        public double fixed_view_yaw_degrees;
        public float fixed_view_qx,fixed_view_qy,fixed_view_qz,fixed_view_qw;
        public int seed, member, headSeed, headSeedWindowIndex;
        public double unitsPerL, originX, originZ, rootY, eyeHeightSceneUnits, sourceDtSeconds, headDtSeconds, durationSeconds;
        public float headGoldenError, headEventGoldenError, headRootInnovationGoldenError, headCombinedGoldenError;
        public bool onlineTranslationInference=false, oldRootApplied=false, oldHeadLocalTranslationApplied=false;
        public bool translation_enabled,simulated_head_rotation_enabled,real_device_tracking=false;
        public int startupWarmupRenderFrames=3;
    }
    [Serializable] public sealed class CompletionRecord
    {
        public string status, reason, clipId, finishedUtc, playbackMode, error,motion_mode;
        public int renderedFrames, headGeneratedSteps, seekEpochs, screenshotsRequested;
        public double modelSeconds, wallSeconds, maximumRootMappingError, maximumCameraHorizontalError;
        public bool oldTranslationApplied=false, scientificAcceptanceClaimed=false;
        public string[] screenshotPaths;
    }
}
