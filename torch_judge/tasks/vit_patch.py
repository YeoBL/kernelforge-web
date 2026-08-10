"""ViT Patch Embedding task."""

TASK = {
    "title": "ViT Patch Embedding",
    "difficulty": "Medium",
    "function_name": "PatchEmbedding",
    "explanation": """
A Vision Transformer cannot directly consume a 2-D image the way a
convolutional network does. Patch embedding cuts the image into non-overlapping
square tiles, flattens each tile into a vector, and linearly projects every
tile to the transformer's token width. Each image patch becomes one token.

**Constructor contract**

- `img_size: int` — expected square image height and width.
- `patch_size: int` — side length `P` of each square patch; it divides
  `img_size`.
- `in_channels: int` — image channels `C` (for example, 3 for RGB).
- `embed_dim: int` — width of each output patch token.
- Store `num_patches = (img_size // patch_size) ** 2` and
  `proj = nn.Linear(in_channels * patch_size * patch_size, embed_dim)`.

**Forward contract**

- Input `x`: floating tensor `(batch, channels, height, width)`, normally
  `(B, C, img_size, img_size)`.
- Output: `(B, num_patches, embed_dim)`, preserving dtype and device.
- Patches are ordered left-to-right within a row, then top-to-bottom.

Example: `(2, 3, 32, 32)` with `patch_size=8` contains a 4-by-4 grid, so it
becomes 16 flattened vectors of length `3*8*8=192`, then returns `(2, 16,
embed_dim)` after projection.
""",
    "hint": "Reshape image into patches: (B, C, H, W) -> (B, num_patches, C*P*P). Then project with nn.Linear(C*P*P, embed_dim). num_patches = (img_size/patch_size)^2.",
    "hints": [
        "Picture the image as a grid of patches. If `H=W=32` and `P=8`, there are `4*4=16` patches per image.",
        "First reshape `(B, C, H, W)` into `(B, C, H/P, P, W/P, P)`. The two `P` axes contain pixels inside one patch.",
        "Permute so the patch-grid axes come before `C` and the two inside-patch axes: `(B, H/P, W/P, C, P, P)`. Then flatten the last three axes.",
        "Create `self.proj = nn.Linear(C * P * P, embed_dim)` and return it applied to the `(B, number_of_patches, C*P*P)` tensor. Use `reshape` after `permute`, since the tensor is not contiguous.",
    ],
    "examples": [
        {
            "title": "An RGB image becomes patch tokens",
            "input": "patches = PatchEmbedding(img_size=32, patch_size=8, in_channels=3, embed_dim=64)\nx = torch.randn(2, 3, 32, 32)\ny = patches(x)",
            "output": "patches.num_patches == 16\ny.shape == (2, 16, 64)",
            "explanation": "Each image has a 4-by-4 patch grid. Every 3-by-8-by-8 patch is flattened from 192 values and projected to one 64-feature token.",
        },
        {
            "title": "Patch order is row-major",
            "input": "image = torch.arange(16).reshape(1, 1, 4, 4)\n# patch_size = 2",
            "output": "flattened_patches == [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]",
            "explanation": "The first patch is the top-left 2-by-2 tile, followed by the top-right tile, then the two tiles on the next row.",
        },
        {
            "title": "Channels are part of each patch vector",
            "input": "patches = PatchEmbedding(8, 4, in_channels=1, embed_dim=6)\nx = torch.randn(3, 1, 8, 8)\ny = patches(x)",
            "output": "patches.proj.in_features == 1 * 4 * 4 == 16\ny.shape == (3, 4, 6)",
            "explanation": "For a grayscale image each patch contains 16 values rather than the 48 values an RGB patch would contain. The same patching logic works for either channel count.",
        },
    ],
    "tests": [
        {
            "name": "Output shape",
            "code": "\nimport torch, torch.nn as nn\ntorch.manual_seed(0)\npe = {fn}(img_size=32, patch_size=8, in_channels=3, embed_dim=64)\nassert isinstance(pe, nn.Module)\nout = pe(torch.randn(2, 3, 32, 32))\nassert out.shape == (2, 16, 64), f'Shape: {out.shape}, expected (2, 16, 64)'\n"
        },
        {
            "name": "num_patches attribute",
            "code": "\nimport torch\npe = {fn}(img_size=224, patch_size=16, in_channels=3, embed_dim=768)\nassert pe.num_patches == 196, f'num_patches: {pe.num_patches}'\n"
        },
        {
            "name": "Different image sizes",
            "code": "\nimport torch\ntorch.manual_seed(1)\npe = {fn}(img_size=64, patch_size=16, in_channels=1, embed_dim=32)\nout = pe(torch.randn(1, 1, 64, 64))\nassert out.shape == (1, 16, 32), f'Shape: {out.shape}'\n"
        },
        {
            "name": "Gradient flow",
            "code": "\nimport torch\ntorch.manual_seed(2)\npe = {fn}(img_size=32, patch_size=8, in_channels=3, embed_dim=64)\nx = torch.randn(1, 3, 32, 32, requires_grad=True)\npe(x).sum().backward()\nassert x.grad is not None, 'x.grad is None'\nassert pe.proj.weight.grad is not None, 'Projection weight did not receive a gradient'\n"
        },
        {
            "name": "Projection parameter contract",
            "code": "\nimport torch, torch.nn as nn\npe = {fn}(img_size=12, patch_size=3, in_channels=2, embed_dim=7)\nassert hasattr(pe, 'proj') and isinstance(pe.proj, nn.Linear), 'Need self.proj as nn.Linear'\nassert pe.proj.weight.shape == (7, 18), f'Projection weight shape: {pe.proj.weight.shape}, expected (7, 18)'\nassert pe.num_patches == 16, f'Expected 16 patches, got {pe.num_patches}'\n"
        },
        {
            "name": "Patch contents and ordering",
            "code": "\nimport torch\npe = {fn}(img_size=4, patch_size=2, in_channels=1, embed_dim=4)\nwith torch.no_grad():\n    pe.proj.weight.copy_(torch.eye(4))\n    pe.proj.bias.zero_()\nx = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)\nexpected = torch.tensor([[[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]], dtype=torch.float32)\nout = pe(x)\nassert torch.equal(out, expected), f'Patches are flattened or ordered incorrectly. Got {out}'\n"
        },
        {
            "name": "Preserves floating-point dtype",
            "code": "\nimport torch\ntorch.manual_seed(3)\npe = {fn}(img_size=8, patch_size=4, in_channels=1, embed_dim=6).double()\nx = torch.randn(2, 1, 8, 8, dtype=torch.float64)\nout = pe(x)\nassert out.dtype == torch.float64, f'Expected float64 output, got {out.dtype}'\nassert out.shape == (2, 4, 6), f'Unexpected shape: {out.shape}'\n"
        }
    ]
}
