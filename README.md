# Armored Warfare Vehicle Resource Extractor

[![中文版本](https://img.shields.io/badge/README-%E4%B8%AD%E6%96%87-red)](README.zh-CN.md) | [![English Version](https://img.shields.io/badge/README-English-blue)](README.md)

**Armored Warfare Vehicle Resource Extractor** extracts vehicle models, textures, skeletons, and nonlinear animation (NLA) tracks from your local *Armored Warfare* installation and saves them as a Blender project (`.blend`). Before exporting, you can preview the **intact**, **armor**, and **wreck** models in your browser and switch between available module presets and vehicle skins.

## Download and launch

Make sure you have Blender and the *Armored Warfare* game client installed.

1. Open **Releases**, download `AWVRE.zip`, and extract the entire archive.
2. Double-click `Armored Warfare Vehicle Resource Extractor.exe` in the extracted folder. Keep the launcher window open while using the tool.
3. The interface opens in your browser. If it opens in Chinese, click the UK flag in the upper-right corner to switch to English.

> If your browser doesn't open automatically, copy the URL shown after `Listening` in the launcher window, paste it into your browser's address bar, and press Enter.

### First-time setup

Click **Settings** in the upper-right corner. Use **Browse** to set the first three paths. You can keep the default folders for the last two.

| Setting | What to select |
| --- | --- |
| Game root folder | The game installation folder containing `gamesdk`, `engine`, and `localization` |
| Model export path | The folder where you want to save models and textures |
| Blender executable | The `blender.exe` file in your Blender installation folder |
| Preview cache folder | Defaults to `cache` in the extractor folder |
| Temporary working folder | Defaults to `work` in the extractor folder |

Click **Save**. The extractor writes your settings to `config.json` and starts indexing game assets. It creates `pak_index.jsonl` and `pak_index.meta.json` alongside the executable. When the status changes to **Ready**, you can preview and export vehicles.

## Credits

**Developer** · 響爷Hibiki (dev31080)
