"""visual_vit: visual-word tokenisation for Vision Transformers on brain MRI (built on lucidrains/vit-pytorch).

Light on purpose (no torch import here). Use the submodules:
    from visual_vit.config   import CFG, init_runtime, RT, SOURCE, EXTERNALS
    from visual_vit.data     import describe_inputs, get_data
    from visual_vit.engine   import Runner
    from visual_vit.experiments import stages, pick_best, S
    from visual_vit.analysis import summarize, compare, bar, show_codebook
    from visual_vit.models   import VisualViT, VWNet, build_model, check_vit_pytorch
    from visual_vit.tokenizers import VWTokenizer, VQTokenizer
"""
__version__ = "0.1.0"
