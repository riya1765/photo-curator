#!/bin/bash
# Runs on a new Ubuntu server on AWS. Safe to run again after an update.
#   bash setup.sh DATA_FOLDER
set -euo pipefail
DATA=$(realpath "${1:?Give the folder with photos, output and models}")
cd "$(dirname "$0")"
chmod -R a+rX .. "$DATA"          # files packed on Windows can lose this

if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
fi

token=$(curl -fsS -X PUT -H "X-aws-ec2-metadata-token-ttl-seconds: 60" http://169.254.169.254/latest/api/token)
ip=$(curl -fsS -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/public-ipv4)
site="${ip//./-}.sslip.io"        # a free name that points to this address

secret() { openssl rand -hex 16; }
if [ ! -f .env ]; then            # keep the codes and the password on a second run
  umask 077
  printf 'DB_PASSWORD=%s\nGUEST_CODE=%s\nTEAM_CODE=%s\n' "$(secret)" "$(secret)" "$(secret)" > .env
fi
sed -i '/^SITE=/d;/^DATA=/d' .env
printf 'SITE=%s\nDATA=%s\n' "$site" "$DATA" >> .env

sudo docker compose up -d --build
. ./.env
echo "Waiting for the secure address (up to 3 minutes)..."
for _ in $(seq 36); do
  if curl -fsS -o /dev/null "https://$SITE/?code=$GUEST_CODE" -L -c /tmp/c -b /tmp/c 2>/dev/null; then
    rm -f /tmp/c
    echo
    echo "IT WORKS"
    echo "Guest link: https://$SITE/?code=$GUEST_CODE"
    echo "Team link:  https://$SITE/?code=$TEAM_CODE"
    exit 0
  fi
  sleep 5
done
echo "Not ready yet. Last messages:"
sudo docker compose logs --tail 30
exit 1
