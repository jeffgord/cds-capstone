# Deploying the search app

How to put the API and UI on one small Linux VM with HTTPS. The steps use Azure, but any Ubuntu VM works: skip the `az` commands and open ports 80 and 443 in your provider's firewall instead.

There are two versions of the app. **English** searches the 1,000 English books with `BAAI/bge-base-en-v1.5` (index `gutenberg_faiss_test/`). **Multilingual** searches all 3,307 books in eight languages with `BAAI/bge-m3` (index `gutenberg_faiss_multilingual/`), detects the query's language and adds a language menu. The steps below cover both; where they differ, it says so. If the VM already runs the English version, see [Switching an English deployment to multilingual](#switching-an-english-deployment-to-multilingual).

The setup is one process and one proxy:

- `uvicorn` runs the FastAPI app on `127.0.0.1:8000`. It serves both the API (`/api/...`) and the UI (`web/`), so there's no separate frontend host.
- Caddy listens on 80/443, gets a free HTTPS certificate automatically, and forwards everything to uvicorn.
- systemd keeps uvicorn running and restarts it on a crash or a reboot.

## What you need

- A VM with **at least 4 GB of RAM**. Azure's `Standard_B2als_v2` (2 vCPU, 4 GB) works. The English version takes about 1 GB once loaded. The multilingual one shows about 1.4 GB used on the 4 GB VM (measured 2026-11-29; bge-m3's 2.3 GB of weights mostly count as reclaimable file cache). Add a swap file for it anyway (step 2b), as a safety net.
- Ubuntu 24.04, about 30 GB of disk (the install uses about 6 GB).
- No GPU. Everything runs on CPU.
- A hostname. Azure gives a free one (`<dns-label>.<region>.cloudapp.azure.com`), and Caddy needs one to issue the certificate.

## 1. Create the VM (Azure)

```sh
az group create -n <resource-group> -l <region>
az vm create -g <resource-group> -n <vm-name> --image Ubuntu2404 --size Standard_B2als_v2 \
  --admin-username azureuser --ssh-key-values ~/.ssh/<key>.pub \
  --os-disk-size-gb 30 --storage-sku StandardSSD_LRS --public-ip-sku Standard --nsg-rule NONE

# Web traffic from anywhere, SSH only from your own IP.
az network nsg rule create -g <resource-group> --nsg-name <vm-name>NSG -n web --priority 1010 \
  --access Allow --protocol Tcp --direction Inbound --destination-port-ranges 80 443 --source-address-prefixes Internet
az network nsg rule create -g <resource-group> --nsg-name <vm-name>NSG -n ssh --priority 1000 \
  --access Allow --protocol Tcp --direction Inbound --destination-port-ranges 22 \
  --source-address-prefixes $(curl -s https://api.ipify.org)/32

# Free hostname: <dns-label>.<region>.cloudapp.azure.com
az network public-ip update -g <resource-group> -n <vm-name>PublicIP --dns-name <dns-label>
```

## 2. Install the app

SSH in (`ssh -i ~/.ssh/<key> azureuser@<hostname>`), then:

```sh
sudo apt-get update && sudo apt-get install -y python3-venv python3-pip git
git clone --recurse-submodules https://github.com/jeffgord/cds-capstone.git
cd cds-capstone
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
# CPU-only PyTorch: the VM has no GPU, and the default wheel pulls ~2 GB of CUDA libraries.
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt -r api/requirements.txt
```

Ubuntu 24.04's Python 3.12 works fine. `api/requirements.txt` includes `lingua-language-detector`, which the multilingual version uses to detect the query's language.

## 2b. Swap file (multilingual only)

A safety net for the 4 GB VM: if memory runs out for a moment, for example while bge-m3 loads, Linux moves some of it to disk instead of killing the app. It uses disk space only, so it's free.

```sh
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab   # keep it after reboots
```

After the app is running (step 4), `free -h` shows real use. If "used" stays under about 3.5 GB, swap is only a backup and searches stay fast. On the current VM it's about 1.4 GB used and swap stays empty.

## 3. Build the index and fetch covers

The index (`gutenberg_faiss_test/`) and covers (`data/raw/covers/`) aren't in git, so build them on the VM. This also downloads the embedding model.

```sh
nohup .venv/bin/python build_index.py > build.log 2>&1 &     # ~40 min on 2 CPU cores, vs ~1 min on a laptop GPU
nohup .venv/bin/python ingestion/download_covers.py > covers.log 2>&1 &   # optional, ~11 min, ~18 MB
```

Using `nohup` keeps them running if SSH drops. To save the 40 minutes, you can build on a laptop and copy the folder over instead: `scp -r gutenberg_faiss_test azureuser@<hostname>:cds-capstone/`. It has to be built with the same model the server uses. Without covers, the UI loads them from gutenberg.org.

**Multilingual:** don't build the index on the VM. bge-m3 on 2 CPU cores would take several hours, versus about 22 minutes on a laptop GPU. Build it on a laptop and copy it over (111 MB), then download the model once on the VM, since the service runs offline:

```sh
# on the laptop, from the repo root
python build_index.py --model BAAI/bge-m3 --index-dir gutenberg_faiss_multilingual
scp -r gutenberg_faiss_multilingual azureuser@<hostname>:cds-capstone/

# on the VM: the model, without the ONNX copy and README images (~2.3 GB)
.venv/bin/hf download BAAI/bge-m3 --exclude "onnx/*" --exclude "imgs/*"
```

Check it before going further:

```sh
.venv/bin/python search_cli.py "peaceful diplomacy without military conflict"   # English index
SEARCH_MODEL=BAAI/bge-m3 SEARCH_INDEX_DIR=gutenberg_faiss_multilingual \
  .venv/bin/python search_cli.py "geschichte der philosophie"                  # multilingual index
```

## 4. Run it as a service

Create `/etc/systemd/system/cds-search.service`:

```ini
[Unit]
Description=cds-capstone search API and UI
After=network-online.target

[Service]
User=azureuser
WorkingDirectory=/home/azureuser/cds-capstone
# The model was downloaded during build_index.py; skip Hugging Face network checks on start.
Environment=HF_HUB_OFFLINE=1
# English version:
ExecStart=/home/azureuser/cds-capstone/.venv/bin/uvicorn api.app:app --host 127.0.0.1 --port 8000
# Multilingual version instead (same address and port, so Caddy needs no change):
# ExecStart=/home/azureuser/cds-capstone/.venv/bin/python -m api --multilingual
Restart=always

[Install]
WantedBy=multi-user.target
```

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now cds-search
curl -s 127.0.0.1:8000/api/health    # "ready": true within a minute, once the model has loaded
```

Search settings (`SEARCH_INDEX_DIR`, `SEARCH_MODEL`, `SEARCH_QUERY_PREFIX`; see [api/README.md](../api/README.md)) go in as more `Environment=` lines. `python -m api --multilingual` sets the model, index and language detection itself.

## 5. HTTPS with Caddy

```sh
sudo apt-get install -y debian-keyring debian-archive-keyring apt-transport-https curl
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list
sudo apt-get update && sudo apt-get install -y caddy
```

Replace `/etc/caddy/Caddyfile` with:

```
<hostname> {
	encode gzip
	reverse_proxy 127.0.0.1:8000
}
```

```sh
sudo systemctl reload caddy
curl -s https://<hostname>/api/health
```

Caddy gets and renews the certificate on its own. Ports 80 and 443 have to be open to the internet for that.

## Updating

After new commits land on `main`:

```sh
cd ~/cds-capstone && git pull --ff-only && sudo systemctl restart cds-search
```

Votes from the result thumbs are in `~/cds-capstone/data/feedback.jsonl`, one JSON line each. Pulling never touches it (it's gitignored), but deleting the VM does, so copy it off first: `scp azureuser@<hostname>:cds-capstone/data/feedback.jsonl .`

Rebuild the index (step 3) only when `data/books/` or what gets embedded changes. Pulling UI or API code needs only the restart. Browsers pick up new UI files without a hard refresh, because the app tells them to revalidate.

If SSH is blocked (for example your IP changed), Azure can run the same command without SSH:

```sh
az vm run-command invoke -g <resource-group> -n <vm-name> --command-id RunShellScript \
  --scripts "cd /home/azureuser/cds-capstone && sudo -u azureuser git pull --ff-only && systemctl restart cds-search"
```

To let your new IP in again, update the `ssh` firewall rule with `--source-address-prefixes $(curl -s https://api.ipify.org)/32`.

## Switching an English deployment to multilingual

On a VM that already runs the English version from this guide:

1. Pull and install the new dependency: `cd ~/cds-capstone && git pull --ff-only && .venv/bin/pip install -r api/requirements.txt`
2. Add the swap file (step 2b).
3. Copy the index from a laptop and download the model (the multilingual part of step 3).
4. In `/etc/systemd/system/cds-search.service`, swap the `ExecStart` line for the multilingual one (step 4), then `sudo systemctl daemon-reload && sudo systemctl restart cds-search`.
5. Check: `curl -s 127.0.0.1:8000/api/health` should show `"ready": true`, `"multilingual": true` and `"model": "BAAI/bge-m3"` (about 12 seconds after the restart), and `free -h` how much memory it uses.

Keep a copy of the English service file before editing it (`sudo cp /etc/systemd/system/cds-search.service /etc/systemd/system/cds-search.service.english-backup`); the current VM has one.

To go back, restore the English `ExecStart` line (or copy the backup over the service file), then `sudo systemctl daemon-reload && sudo systemctl restart cds-search`. The English index is untouched.

## Hosting the UI separately (optional)

The UI is static files, so it can live on a static host (for example Cloudflare Pages) with the API on the VM:

- In `web/config.js`, set `apiBase` to the API's URL, e.g. `"https://<hostname>"`.
- On the VM, allow the UI's origin with `Environment=CORS_ORIGINS=https://<ui-site>` in the service file, then restart.

## Troubleshooting

- **`/api/health` says not ready, or 503 on search.** The model is still loading (up to a minute), or the index folder is missing. Check with `journalctl -u cds-search -n 50`.
- **Caddy has no certificate.** The hostname has to resolve to the VM, and port 80 has to be open. Check with `journalctl -u caddy -n 50`.
- **Killed during `pip install` or `build_index.py`.** Out of memory. Use a VM with 4 GB or more.
- **Multilingual service keeps restarting, or `dmesg` shows "Out of memory: Killed process".** bge-m3 didn't fit. Check the swap file is on (`swapon --show`). If it still doesn't fit, switch back to the English version.
- **Slow first search after a restart.** That's normal, the model loads in the background. After that a search takes about 50 ms on 2 CPU cores with the English model. With bge-m3 the model is ready about 12 seconds after a restart; the first search then takes about 8 seconds while it warms up, and later ones 0.2–0.5 s (measured 2026-11-29).

## Cost and shutting down

A 2 vCPU / 4 GB burstable VM runs about $30 a month. When it's not needed:

```sh
az vm deallocate -g <resource-group> -n <vm-name>   # pause: only disk and IP are billed, a few dollars a month
az vm start -g <resource-group> -n <vm-name>        # resume; systemd starts the app again
az group delete -n <resource-group>                 # delete everything
```
