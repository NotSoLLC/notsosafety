FROM debian:trixie-slim
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates clamav-daemon clamav-freshclam clamdscan clamav \
    && apt-get clean \
    && groupadd -g 10001 scanners && usermod -aG scanners clamav \
    && install -d -o clamav -g scanners -m 2750 /run/clamav \
    && chown clamav:clamav /var/lib/clamav
COPY clamd.conf freshclam.conf /etc/clamav/
USER clamav
CMD ["clamd","--foreground=true"]
