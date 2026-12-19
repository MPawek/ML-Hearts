# M0: 115-feature observation variant

Current-state baseline: no temporal or opponent-specific augmentation.

This variant is a **reconstructed common-code implementation** based on the latest uploaded M2b source. Only the shared observation features selected by `model_config.py` differ; the training and evaluation logic is identical across all four folders.

**Not an authenticated historical training snapshot.** Compare with `git show <commit>:Final_Model.py` and `git show <commit>:hearts_env.py` and verify original checkpoints before making historical reproduction claims.

From the repository root on PowerShell:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python .\experiments\generated\M0\Final_Model.py --quiet
```

The script prompts for `train`, `val` or `play`. `val` requires an already trained checkpoint with the correct observation dimension; `train` produces fresh weights.
