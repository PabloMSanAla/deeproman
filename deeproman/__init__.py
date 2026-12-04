import warnings

# MAST files are written with newer asdf/rad/roman_datamodels than some installs have; the
# version-mismatch and unknown-tag notices are repeated for every file streamed, so silence
# exactly those two categories (all other warnings are left untouched).
try:
    from asdf.exceptions import AsdfConversionWarning, AsdfPackageVersionWarning

    warnings.filterwarnings("ignore", category=AsdfPackageVersionWarning)
    warnings.filterwarnings("ignore", category=AsdfConversionWarning)
except ImportError:  # asdf not installed: nothing to silence
    pass
