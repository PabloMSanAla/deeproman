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

import logging

_QUIET = ("WCS has no clear reference pixel", "WCS has no clear rotation matrix")


class _DropL3WcsNotes(logging.Filter):
    """romancal logs these once per projected image while filling L3 metadata that this
    pipeline never uses (cutouts carry a custom WCS). Drop only these two messages."""

    def filter(self, record):
        return not record.getMessage().startswith(_QUIET)


logging.getLogger("romancal.resample._l3_wcs").addFilter(_DropL3WcsNotes())
