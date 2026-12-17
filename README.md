# SriyaApp

```sh
cd ~/Desktop/python/SriyaApp
conda activate sriyaai
python src/main.py
```

**Sell 2 Ship** offers the 37 predefined solutions from shell_v1_3. **Other/s** runs the C1 custom engine. Choose a dataset, target and direction. C1 determines whether to use regression or classification. Both workflows share EDA, Score, Correlate, Predictions, Improve and Agentic. Expand chart names in EDA to view the charts.

## Connect the hosted Agentic workflow

The app uses the v1.3 shell's Agentic prompts and validation. Analysis generates model findings on-device and automatically requests hosted narration when the connection is enabled. Provider keys stay in the shell’s existing configuration.

```sh
cd ~/Desktop/python/SriyaApp
conda activate sriyaai
export SRIYA_NARRATION_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
printf '%s\n' "$SRIYA_NARRATION_TOKEN"
python tools/narration_server.py ../shell_v1_3
```

On an Android emulator connected to the Mac:

```sh
adb reverse tcp:8765 tcp:8765
```

Open **Agent connection** in the app once. Enter `http://127.0.0.1:8765` and the server access token, then select **Save connection**. Selecting **Run analysis** starts the configured agent automatically. The **Agentic** tab shows the provider and report. A remote server origin requires HTTPS. For Mac startup, you can also pass `SRIYA_NARRATION_URL` and `SRIYA_NARRATION_TOKEN` in the app environment.

The hosted request contains the shell’s report evidence, potentially including KPI, driver, segment, supplier or facility labels. Uploaded files remain on the device. When the host is unavailable or the narration fails the shell's validation, the app can present the local report.

## Build and test

```sh
python tools/bundle_shell.py ../shell_v1_3
SRIYA_TEST_SHELL=1 PYTHONPATH=src python -B -m unittest discover -s tests -v
flet build apk --arch arm64-v8a
```

The bundle stages analytics sources and checked-in configuration. The Django website continues to handle account, licensing, credits and Stripe checkout.
