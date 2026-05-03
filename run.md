cd /home/hlk/codespace/OSWorld

mkdir -p ~/.ssh
install -m 600 /mnt/c/Users/32026/.ssh/id_ed25519 ~/.ssh/id_ed25519_evoweb

ssh -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -o StrictHostKeyChecking=accept-new \
  -L 18011:127.0.0.1:8011 \
  -p 31346 \
  -i /home/hlk/.ssh/id_ed25519_evoweb \
  root@47.79.124.13



env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    NO_PROXY=127.0.0.1,localhost \
    no_proxy=127.0.0.1,localhost \
    OSWORLD_OPENAI_TIMEOUT=600 \
conda run --no-capture-output -n osworld \
  python scripts/python/run_multienv_qwen35vl.py \
    --provider_name docker \
    --headless \
    --observation_type screenshot \
    --model qwen35-base \
    --base_url http://127.0.0.1:18011/v1 \
    --api_key dummy \
    --sleep_after_execution 3 \
    --max_steps 15 \
    --num_envs 4 \
    --client_password password \
    --image_max 3 \
    --max_tokens 32768 \
    --result_dir ./results/qwen35-base_20260503 \
    --log_level INFO