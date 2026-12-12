"""Reviewed Host deferrals. Never derive permissions from the live discovery result.

The original 70 identities and reasons are independently checked against
the frozen SR1 evidence. All 70 must also pass on the pinned CPU runner.
"""
from __future__ import annotations

# One reason per class. Names use the top-level discovery convention.
_GROUPS = (
    ("test_parameter_policy_anima_runtime_smoke.ParameterPolicyAnimaRuntimeSmokeTests",
     "runtime dependencies are not installed", (
         "test_anima_full_dit_and_qwen_ownership",
     )),
    ("test_parameter_policy_execution_gpu_runtime.ExecutionGpuRuntimeEvidenceTests",
     "torch is not installed", (
         "test_bfloat16_tensor_fingerprint_is_stable_and_sensitive",
         "test_gradient_evidence_records_missing_and_present_gradients",
         "test_muon_state_fingerprint_survives_fresh_optimizer_load",
         "test_state_fingerprint_is_mapping_order_independent",
         "test_zero_tensor_records_nonzero_false",
     )),
    ("test_parameter_policy_full_runtime_smoke.ParameterPolicyFullRuntimeSmokeTests",
     "runtime dependencies are not installed", (
         "test_dreambooth_text_encoder_only_backpropagates_through_frozen_unet",
         "test_flux_partial_component_owns_only_double_stream",
         "test_sdxl_structural_freeze_never_enters_optimizer",
     )),
    ("test_parameter_policy_network_runtime_smoke.ParameterPolicyNetworkRuntimeSmokeTests",
     "runtime dependencies are not installed", (
         "test_component_lr_logging_survives_accelerate_scheduler_wrapper",
         "test_pre_routing_train_flags_use_validated_policy_loader",
         "test_sd3_clip_pair_survives_real_accelerator_prepare",
     )),
    ("test_parameter_policy_qg2b3c_sr1_real_late_cpu.QG2B3CSR1RealLateCPUTests",
     "CPU Torch runtime is mandatory in SR1 CI", (
         "test_cpu01_real_late_rejects_policy_content_replacement_before_scan",
         "test_cpu02_real_late_rejects_live_effective_config_drift_before_scan",
         "test_cpu03_real_late_rejects_backend_and_ack_drift_before_scan",
         "test_cpu04_real_late_shared_loader_rejects_ambiguous_json_before_scan",
         "test_cpu05_real_late_held_full_bf16_rejects_before_scan",
         "test_cpu06_real_late_reclassification_drift_rejects_before_scan",
     )),
    ("test_parameter_policy_torch_runtime_smoke.ParameterPolicyTorchRuntimeSmokeTests",
     "Step 5D runtime dependencies are installed only in the dedicated smoke job.", (
         "test_accelerate_prepare_accumulation_and_state_round_trip",
         "test_all_supported_schedulefree_optimizers_run_without_external_scheduler",
         "test_mixed_runtime_steps_and_scheduler_groups_share_live_children",
         "test_muon_accumulation_suppresses_unsynced_step_on_cpu",
         "test_muon_adamw_explicit_fallback_accumulation_on_cpu",
         "test_muon_adamw_explicit_fallback_state_round_trip",
         "test_muon_adamw_explicit_fallback_uses_real_production_routing",
         "test_muon_state_round_trip_restores_group_step_and_coefficients",
         "test_optimizer_and_scheduler_metadata_mismatch_fail_closed",
         "test_real_pinned_muon_uses_only_muon_groups_and_steps_on_cpu",
         "test_runtime_job_uses_exact_pinned_versions",
         "test_schedulefree_eval_checkpoint_resumes_in_train_mode_and_matches_reference",
     )),
    ("test_parameter_policy_trainer_runtime_smoke.ParameterPolicyTrainerRuntimeSmokeTests",
     "runtime dependencies are not installed", (
         "test_accelerate_accumulation_two_suppresses_first_physical_step",
         "test_accelerator_load_state_accepts_same_scheduler_identity",
         "test_baseline_execution_environment_is_noop_for_multi_process",
         "test_baseline_manifest_metadata_diagnostics_and_log_shape_remain_exact",
         "test_baseline_session_has_no_execution_contract_or_root_refs",
         "test_checkpoint_save_hook_rejects_mutated_runtime_before_manifest_write",
         "test_dead_execution_root_fails_closed_without_strong_module_reference",
         "test_explicit_or_non_cuda_device_comparison_does_not_query_current_cuda",
         "test_full_bf16_checkpoint_progress_tracks_resume_optimizer_step",
         "test_full_bf16_checkpoint_rejects_mixed_bf16_before_state_mutation",
         "test_full_bf16_direct_trainer_fails_before_parameter_scan",
         "test_full_bf16_dtype_contract_accepts_trainable_bf16_and_frozen_fp32",
         "test_full_bf16_dtype_contract_rejects_trainable_fp32",
         "test_full_bf16_epoch_start_does_not_rescan_live_roots",
         "test_full_bf16_live_root_identity_accepts_unchanged_model",
         "test_full_bf16_live_root_identity_rejects_alias_topology_mutation",
         "test_full_bf16_live_root_identity_rejects_in_place_shape_change",
         "test_full_bf16_live_root_identity_rejects_parameter_replacement",
         "test_full_bf16_manifest_contains_execution_identity_and_validates_same_identity",
         "test_full_bf16_metadata_diagnostics_and_log_include_execution_identity",
         "test_full_bf16_multi_process_environment_fails_closed",
         "test_full_bf16_non_no_distributed_type_fails_closed",
         "test_full_bf16_optimizer_managed_scheduler_persists_execution_identity",
         "test_full_bf16_post_resume_rechecks_live_root_identity",
         "test_full_bf16_post_resume_rejects_progress_without_optimizer_restore",
         "test_full_bf16_real_module_cast_prepare_and_finalize_passes",
         "test_full_bf16_requested_resume_requires_loaded_progress",
         "test_full_bf16_runtime_contract_checks_dtype_without_optimizer_audit",
         "test_implicit_cuda_device_uses_current_cuda_device",
         "test_malformed_execution_manifest_pair_gets_execution_specific_error",
         "test_manifest_v2_metadata_diagnostics_and_finalize_contract",
         "test_mixed_bf16_checkpoint_rejects_full_bf16_before_state_mutation",
         "test_mock_qualified_full_bf16_session_captures_contract_and_weak_roots",
         "test_optimizer_managed_scheduler_ignores_unused_global_scheduler_fields",
         "test_runtime_contract_detects_frozen_optimizer_leak",
         "test_runtime_contract_detects_requires_grad_mutation_with_phase",
         "test_runtime_contract_detects_trainable_device_mismatch",
         "test_runtime_device_comparison_resolves_only_implicit_cuda_alias",
         "test_scheduler_mismatch_fails_before_optimizer_or_scheduler_state_mutation",
         "test_session_owns_freeze_scheduler_prepare_device_and_manifest",
     )),
)
DEFERRED = {
    f"{cls}.{method}": reason
    for cls, reason, methods in _GROUPS
    for method in methods
}
LATE_MODULE = "test_parameter_policy_qg2b3c_sr1_real_late_cpu"
ANIMA_MODULES = frozenset(i.split(".")[0] for i in DEFERRED) - {LATE_MODULE}
