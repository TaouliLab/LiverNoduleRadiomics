"""Code of the study: cohort, mask transfer, radiomics, feature selection, model development, statistics, figures."""
import os

# Shared server: numerical libraries take every core unless told otherwise. Default to 2 threads per process;
# batch steps multiply this by a bounded number of worker processes (config `workers`).
for _name in ("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "2")
# GPUs stay hidden unless a step asks for one with common.use_gpu(), so CPU work never lands on a shared GPU.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
