# Source this file from the project root. Re-sourcing does not duplicate paths.
blast_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case ":${PATH}:" in
    *":$blast_root/.venv/bin:"*) ;;
    *) export PATH="$blast_root/.venv/bin:$PATH" ;;
esac
for directory in "$blast_root/src" "$blast_root"; do
    case ":${PYTHONPATH:-}:" in
        *":$directory:"*) ;;
        *) export PYTHONPATH="$directory${PYTHONPATH:+:$PYTHONPATH}" ;;
    esac
done
unset blast_root directory
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
if [[ -n ${BLAST_GPU:-} ]]; then
    if [[ $BLAST_GPU == cpu ]]; then
        export CUDA_VISIBLE_DEVICES=""
    else
        export CUDA_VISIBLE_DEVICES="$BLAST_GPU"
    fi
fi
