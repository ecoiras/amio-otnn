@echo off
setlocal EnableExtensions
rem ============================================================================
rem  Rerun every experiment of the AMIO paper on this machine, one after another.
rem
rem  Usage, in cmd:   run_all_experiments.bat [first_step]
rem    first_step   resume from this step (1-11) after an interruption; default 1.
rem
rem  Needs the .venv-amio virtual environment in the repository root.
rem  Each step's full output goes to results\logs\step_NN_*.log. To watch a step
rem  while it runs, open a second cmd window and type:
rem    powershell Get-Content results\logs\step_01_suites_a_b.log -Wait
rem  The script stops at the first step that fails.
rem ============================================================================

cd /d "%~dp0"
set "START=%~1"
if "%START%"=="" set "START=1"

if not exist ".venv-amio\Scripts\activate.bat" (
    echo [ERROR] .venv-amio was not found in %CD%. Create it first.
    exit /b 1
)
call ".venv-amio\Scripts\activate.bat"

rem UTF-8 output (the scripts print non-ASCII characters) and live log updates
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
if not exist "results\logs" mkdir "results\logs"

python -c "import sys, torch; ok = torch.cuda.is_available(); print('PyTorch', torch.__version__, '| CUDA', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0) if ok else 'none'); sys.exit(0 if ok else 1)"
if errorlevel 1 (
    echo [ERROR] PyTorch cannot see a CUDA GPU. Fix the environment, then run this again.
    exit /b 1
)
echo Starting at step %START% of 11.
call :stamp "Run started"

if %START% LEQ 1 (
    call :begin 1 "Suites A and B, 20 seeds"
    python experiments\jgo_phase1_experiments.py --seeds 20 --outdir results > results\logs\step_01_suites_a_b.log 2>&1
    if errorlevel 1 goto :failed
    call :done 1
)

if %START% LEQ 2 (
    call :begin 2 "Splitting check and Suite B fidelity"
    python experiments\check_p0_split_and_spearman.py > results\logs\step_02_p0_split_spearman.log 2>&1
    if errorlevel 1 goto :failed
    copy /Y "jgo_results\p0_split_and_spearman.json" "results\p0_split_and_spearman.json" > nul
    if errorlevel 1 goto :failed
    call :done 2
)

if %START% LEQ 3 (
    call :begin 3 "Threshold-inertia ablation, 10 seeds"
    python experiments\check_inertia_ablation.py --seeds 10 --outdir results > results\logs\step_03_inertia.log 2>&1
    if errorlevel 1 goto :failed
    call :done 3
)

if %START% LEQ 4 (
    call :begin 4 "Test 1: local smoothing and activations, 10 seeds"
    python experiments\test1_smoothing_activations.py --seeds 10 --outdir results > results\logs\step_04_test1.log 2>&1
    if errorlevel 1 goto :failed
    call :done 4
)

if %START% LEQ 5 (
    call :begin 5 "Test 1: Tanh verification, 10 seeds"
    python experiments\test1_verify_tanh.py --seeds 10 --outdir results > results\logs\step_05_test1_tanh.log 2>&1
    if errorlevel 1 goto :failed
    call :done 5
)

if %START% LEQ 6 (
    call :begin 6 "Test 2: depth and high-dimensional scaling, 10 seeds"
    python experiments\test2_depth_and_highdim.py --seeds 10 --outdir results > results\logs\step_06_test2.log 2>&1
    if errorlevel 1 goto :failed
    call :done 6
)

if %START% LEQ 7 (
    call :begin 7 "Test 3: offline MBO and exact MILP, 10 seeds"
    python experiments\test3_offline_mbo_and_milp.py --seeds 10 --outdir results > results\logs\step_07_test3.log 2>&1
    if errorlevel 1 goto :failed
    call :done 7
)

if %START% LEQ 8 (
    call :begin 8 "Test 4: Controls A-E, 10 seeds"
    python experiments\test4_controls.py --seeds 10 --b-cmaes both --b-impl both --outdir results > results\logs\step_08_test4.log 2>&1
    if errorlevel 1 goto :failed
    call :done 8
)

if %START% LEQ 9 (
    call :begin 9 "Test 4: Control E statistics over Steps 1-8"
    python experiments\test4_controls.py --part E --outdir results --results-dir results > results\logs\step_09_test4_control_e.log 2>&1
    if errorlevel 1 goto :failed
    call :done 9
)

if %START% LEQ 10 (
    call :begin 10 "Test 5: sparse and top-censored data, 3 training sets x 10 seeds"
    python experiments\test5_sparse_censored.py --seeds 10 --surrogate-reps 3 --outdir results > results\logs\step_10_test5.log 2>&1
    if errorlevel 1 goto :failed
    call :done 10
)

if %START% LEQ 11 (
    call :begin 11 "Suite B fidelity check and best training designs"
    python experiments\check_suiteb_affine_fidelity.py > results\logs\step_11_fidelity.log 2>&1
    if errorlevel 1 goto :failed
    python experiments\check_best_training_point.py > results\logs\step_11_best_training_point.log 2>&1
    if errorlevel 1 goto :failed
    call :done 11
)

rem The fidelity rebuild must reproduce the Suite B surrogates of Step 1 on this machine.
python -c "import json, sys; t = json.load(open('results/suiteb_fidelity.json'))['tasks']; n = sum(v['rebuild_check']['matches_logged'] is True for v in t.values()); print('Rebuild check:', n, 'of', len(t), 'Suite B surrogates reproduced exactly'); sys.exit(0 if n == len(t) else 2)"
if errorlevel 2 (
    echo [WARNING] The Suite B surrogates were not reproduced exactly. The runs are complete,
    echo           but send results\logs\step_11_fidelity.log along with the results.
)

call :stamp "All steps finished"
echo Logs are in results\logs. Next: commit and push the results folder.
exit /b 0

:failed
call :stamp "FAILED"
echo [ERROR] The step above failed. See its log in results\logs.
echo         After fixing the problem, resume with:  run_all_experiments.bat ^<step number^>
exit /b 1

:begin
echo.
echo ==== Step %~1 of 11: %~2
call :stamp "  started"
exit /b 0

:done
call :stamp "  Step %~1 finished"
exit /b 0

:stamp
echo %~1: %DATE% %TIME%
exit /b 0
