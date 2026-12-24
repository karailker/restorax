import os

# Models in one pipeline allocate very different block sizes. Without this the CUDA
# allocator fragments and a PAL-size preset runs out of memory on a 10 GB card.
# Read at the first CUDA allocation, so it has to be set on import; a user's own value wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
