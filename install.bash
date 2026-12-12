#!/usr/bin/bash
set -e

script_dir="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$script_dir" || exit 1
create_venv=true
with_diffsynth=false

while [ -n "$1" ]; do
    case "$1" in
        --with-diffsynth)
            with_diffsynth=true
            shift
            ;;
        --disable-venv)
            create_venv=false
            shift
            ;;
        *)
            shift
            ;;
    esac
done

check_python_version() {
    local python_cmd="$1"
    local version
    version=$($python_cmd -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    case "$version" in
        3.10|3.11|3.12)
            ;;
        *)
            echo "Unsupported Python $version. DTS v2.0.0 supports Python 3.10-3.12; Python 3.11 is the tested/recommended version."
            exit 1
            ;;
    esac
    if [ "$version" != "3.11" ]; then
        echo "Warning: Python $version is supported by the installer, but DTS v2.0.0 CI and release testing use Python 3.11."
    fi
}

if $create_venv; then
    check_python_version python3
    echo "Creating python venv..."
    python3 -m venv venv
    source "$script_dir/venv/bin/activate"
    echo "active venv"
else
    check_python_version python
fi

if $with_diffsynth && ! command -v uv >/dev/null 2>&1; then
    echo "DiffSynth requires uv. Install uv or omit --with-diffsynth to install only the main environment." >&2
    exit 1
fi

echo "Installing torch & xformers..."

cuda_version=$(nvidia-smi | grep -oiP 'CUDA Version: \K[\d\.]+' || true)

if [ -z "$cuda_version" ]; then
    cuda_version=$(nvcc --version 2>/dev/null | grep -oiP 'release \K[\d\.]+' || true)
fi

if [ -z "$cuda_version" ]; then
    echo "Unable to detect CUDA. DTS v2.0.0 requires a supported NVIDIA CUDA environment."
    exit 1
fi

cuda_major_version=$(echo "$cuda_version" | awk -F'.' '{print $1}')
cuda_minor_version=$(echo "$cuda_version" | awk -F'.' '{print $2}')

echo "CUDA Version: $cuda_version"

if (( cuda_major_version >= 12 )); then
    echo "install torch 2.7.0+cu128"
    python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
    python -m pip install --no-deps xformers==0.0.30 --extra-index-url https://download.pytorch.org/whl/cu128
elif (( cuda_major_version == 11 && cuda_minor_version >= 8 )); then
    echo "install torch 2.4.0+cu118"
    python -m pip install torch==2.4.0+cu118 torchvision==0.19.0+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
    python -m pip install --no-deps xformers==0.0.27.post2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
else
    echo "Unsupported CUDA version: $cuda_version"
    echo "DTS v2.0.0 supports CUDA 11.8 or CUDA 12+ through this installer."
    echo "The old CUDA 11.2/11.6 + PyTorch 1.12 branches are not compatible with the current DTS dependency stack."
    exit 1
fi

echo "Installing deps..."

python -m pip install --upgrade -r requirements.txt

echo "Checking dependency consistency..."
python -m pip check

if $with_diffsynth; then
    echo "Installing the separate .venv-diffsynth environment for MOSS-Image and Krea 2..."
    if ! python "$script_dir/tools/install_diffsynth.py"; then
        echo "DiffSynth installation failed. The main environment is installed. Retry with python tools/install_diffsynth.py" >&2
        exit 1
    fi
else
    echo "The default installer sets up the main environment only. MOSS-Image and Krea 2 also require DiffSynth."
    echo "Use bash install.bash --with-diffsynth on a fresh install or run python tools/install_diffsynth.py to add it now."
fi

echo "Install completed"
