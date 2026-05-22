"""Webhook endpoint validation and security hardening."""

import ipaddress
import logging
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

from src.common.config import Config

logger = logging.getLogger(__name__)

# Private / reserved IP ranges that should not be delivery targets
# unless explicitly allowed.
_PRIVATE_NETWORKS: list[str] = [
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "127.0.0.0/8",
    "0.0.0.0/8",
]

_LOOPBACK_HOSTNAMES: set[str] = {"localhost", "127.0.0.1", "0.0.0.0", "[::1]", "::1"}


@dataclass
class ValidationResult:
    """Result of a webhook endpoint validation."""

    valid: bool
    reason: Optional[str] = None
    hostname: Optional[str] = None
    port: Optional[int] = None


class EndpointValidator:
    """Validates webhook target URLs before delivery.

    Security checks performed:
      - Rejects localhost / loopback addresses by default
      - Rejects private IP ranges (10.x, 172.16-31.x, 192.168.x)
      - Rejects invalid or unparseable URLs
      - Respects ``ALLOW_LOCALHOST`` config flag
    """

    def __init__(self, config: Optional[Config] = None) -> None:
        self._config = config or Config()
        self._allow_localhost = self._config.allow_localhost

    def validate(self, url: str) -> ValidationResult:
        """Validate a webhook target URL.

        Returns a ``ValidationResult`` indicating whether the URL
        is acceptable for webhook delivery.
        """
        if not url or not isinstance(url, str):
            return ValidationResult(valid=False, reason="URL must be a non-empty string")

        try:
            parsed = urlparse(url)
        except Exception as exc:
            logger.warning("Failed to parse URL %r: %s", url, exc)
            return ValidationResult(valid=False, reason=f"URL parse error: {exc}")

        if not parsed.scheme:
            return ValidationResult(valid=False, reason="URL missing scheme (e.g. https://)")

        if parsed.scheme not in ("http", "https"):
            return ValidationResult(
                valid=False,
                reason=f"Unsupported scheme '{parsed.scheme}'; only http/https allowed",
            )

        hostname = parsed.hostname
        if not hostname:
            return ValidationResult(valid=False, reason="URL missing hostname")

        port = parsed.port

        # Check for localhost / loopback hostnames
        if hostname in _LOOPBACK_HOSTNAMES:
            if self._allow_localhost:
                logger.info("Localhost URL %s accepted (ALLOW_LOCALHOST=True)", url)
                return ValidationResult(valid=True, hostname=hostname, port=port)
            return ValidationResult(
                valid=False,
                reason=f"Localhost target '{hostname}' is not allowed; "
                       f"set webhooks.allow_localhost=True to enable",
                hostname=hostname,
                port=port,
            )

        # Resolve hostname to IP addresses
        ip_addresses = self._resolve_hostname(hostname)
        if not ip_addresses:
            # If we can't resolve, let it through — the delivery layer
            # will fail with a connection error if it's genuinely bad.
            logger.info("Could not resolve hostname %s — allowing through", hostname)
            return ValidationResult(valid=True, hostname=hostname, port=port)

        # Check each resolved IP against private / reserved ranges
        for ip_str in ip_addresses:
            try:
                addr = ipaddress.ip_address(ip_str)
            except ValueError:
                continue

            if self._is_private(addr):
                if self._allow_localhost:
                    logger.info(
                        "Private IP %s for %s accepted (ALLOW_LOCALHOST=True)",
                        ip_str, hostname,
                    )
                    return ValidationResult(valid=True, hostname=hostname, port=port)
                return ValidationResult(
                    valid=False,
                    reason=f"Target '{hostname}' resolves to private IP {ip_str}; "
                           f"set webhooks.allow_localhost=True to allow",
                    hostname=hostname,
                    port=port,
                )

        return ValidationResult(valid=True, hostname=hostname, port=port)

    def _resolve_hostname(self, hostname: str) -> list[str]:
        """Resolve a hostname to a list of IP address strings.

        Uses :func:`socket.getaddrinfo` for DNS resolution.
        Returns an empty list on resolution failure.
        """
        import socket

        try:
            info = socket.getaddrinfo(hostname, None)
            addresses: set[str] = set()
            for family, _type, _proto, _cname, sockaddr in info:
                ip = sockaddr[0]
                # Strip IPv6 zone IDs for clean comparison
                if "%" in ip:
                    ip = ip.split("%")[0]
                addresses.add(ip)
            return list(addresses)
        except socket.gaierror:
            logger.warning("DNS resolution failed for hostname: %s", hostname)
            return []
        except Exception as exc:
            logger.warning("Unexpected error resolving %s: %s", hostname, exc)
            return []

    @staticmethod
    def _is_private(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
        """Check if an IP address is in a private/reserved range."""
        if addr.is_private:
            return True
        if addr.is_loopback:
            return True
        if addr.is_multicast:
            # 224.0.0.0/4 — not generally a valid webhook target
            return True
        if addr.is_link_local:
            return True
        # Explicitly check for 0.0.0.0/8
        if isinstance(addr, ipaddress.IPv4Address):
            if int(addr) < 2 ** 24:  # 0.0.0.0/8
                return True
        return False