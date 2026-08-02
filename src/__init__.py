"""Anything-RAG source package (Phase 1: text + documents)."""

# Corporate networks often intercept HTTPS with a custom root certificate that
# Python's default bundle does not trust. truststore makes Python use the OS
# certificate store (where the corporate cert already lives), which fixes model
# downloads from Hugging Face and API calls. Runs before any src.* submodule.
import truststore

truststore.inject_into_ssl()
