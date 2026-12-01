# Submitting Birdsong to the Chrome Web Store

Dashboard: https://chrome.google.com/webstore/devconsole

## 0. Before you start

1. Make sure the popup restyle and custom-model work have landed, then:
   ```sh
   npm install
   npm test
   npm run store:assets -- --screenshots   # promo tiles + popup screenshots into store/assets/
   npm run package:store                   # builds and writes store/birdsong-<version>.zip
   ```
2. Look at every PNG in `store/assets/`. Delete any screenshot that still shows the old popup style.
3. Load `extension/dist` unpacked in a clean Chrome profile and run one encode and one decode on x.com. Reviewers will.
4. Re-read `extension/manifest.json`. If it gained a permission or host permission since `store/LISTING.md` was written, add a justification for it.
5. Commit and push `store/PRIVACY.md` so the privacy policy URL resolves:
   https://github.com/jcpsimmons/birdsong/blob/master/store/PRIVACY.md
6. If the version was already uploaded once, bump `version` in `extension/manifest.json` (and `package.json`) first. The store rejects a repeat version.

## 1. Developer account (one time)

1. Go to the dashboard and sign in with the Google account that should own the listing. Consider a dedicated account for Plausible Deniability Labs rather than a personal Gmail; transferring ownership later is painful.
2. Accept the developer agreement and pay the one-time US$5 registration fee.
3. **Account** tab:
   - Publisher display name: `Plausible Deniability Labs` (or `Josh Simmons`).
   - Contact email: required, and must be verified before you can publish.
   - Trader / non-trader declaration (EU DSA): Birdsong is free and has no monetization, so "non-trader" is the likely answer. If you declare trader, your address and phone number are shown publicly on the listing.
4. Optional: verify `pdl.wtf` in Google Search Console with the same account so you can set it as the Official URL.
5. Turn on 2-Step Verification on the account. Publishing requires it.

## 2. Create the item

1. Click **New item** and upload `store/birdsong-<version>.zip`.
2. The dashboard parses the manifest and opens the draft. Fix any manifest errors it reports and re-upload.

## 3. Store listing tab

Fill from `store/LISTING.md`:

1. **Description:** paste the detailed description block.
2. **Category:** Social & Communication.
3. **Language:** English (United States).
4. **Store icon:** `extension/icons/icon128.png`.
5. **Screenshots:** upload `store/assets/screenshot-*.png` (1280x800). Order: popup, keyring, model.
6. **Small promo tile:** `store/assets/promo-small-440x280.png`.
7. **Marquee promo tile:** `store/assets/promo-marquee-1400x560.png`.
8. **Official URL / Homepage URL / Support URL:** from LISTING.md.
9. Leave the promo video blank unless you have one.

Save draft.

## 4. Privacy practices tab

1. **Single purpose description:** paste from LISTING.md.
2. **Permission justification** boxes: one each for `storage`, `offscreen`, and host permissions. Paste from LISTING.md.
3. **Are you using remote code?** No. Paste the justification if the box appears.
4. **Data usage:** leave every category unchecked; tick the three certifications.
5. **Privacy policy URL:** the GitHub link above (or a pdl.wtf copy).

Save draft.

## 5. Distribution tab

1. **Payments:** free.
2. **Visibility:** start with **Unlisted**. Reasons:
   - An unlisted item goes through the same review, so you find out whether the steganography angle draws objections without a public listing at stake.
   - You can share the link with friends to test real cross-machine decoding before strangers install it.
   - Switching to Public later is one setting in this tab; it does not involve uploading a new package.
   Go **Public** once a few people have decoded each other's posts on different machines.
3. **Regions:** all regions.
4. Optional **Test accounts** / reviewer notes box (if offered): say that the extension needs no login, that the model downloads about 364 MB from Hugging Face on first use (Model tab, Preload Model), and give a sample key and an encoded post so the reviewer can decode one without generating it. For example:
   ```
   No account needed. On first use, open the popup > Model tab > Preload Model (about 364 MB from huggingface.co, cached afterwards).
   To test decoding: Keyring tab > add key "review-test-key-2026" with no handle. Playground tab > Decode, paste the post below.
   <paste a post you encoded with that key, no handle, default vibe>
   ```

## 6. Submit

1. Click **Submit for review**. Choose whether it publishes automatically after approval or waits for you to click Publish. Pick "wait": it lets you check the live listing copy first.
2. New developers and items with host permissions usually get a manual review. Expect several days, sometimes a few weeks.
3. If it is rejected, the email names the policy. Answer in the dashboard's appeal or resubmit with the fix. Do not resubmit unchanged.

## 7. Future updates

Bump `version` in `extension/manifest.json`, run `npm run package:store`, then in the dashboard: item > **Package** > **Upload new package** > Submit for review.

### Automating uploads with the Chrome Web Store API

Once the item exists (the first upload must be by hand), uploads and publishing can be scripted, for example with [`chrome-webstore-upload-cli`](https://github.com/fregante/chrome-webstore-upload-cli):

```sh
npx chrome-webstore-upload-cli@3 upload --source store/birdsong-0.2.0.zip --auto-publish
```

It reads these environment variables:

| Variable | Where it comes from |
| --- | --- |
| `EXTENSION_ID` | The item ID shown in the dashboard (32 letters). |
| `CLIENT_ID` | Google Cloud Console > a project > APIs & Services > enable **Chrome Web Store API** > OAuth consent screen (External, add yourself as test user, or publish the app so the token does not expire after 7 days) > Credentials > Create OAuth client ID, type **Desktop app**. |
| `CLIENT_SECRET` | Same OAuth client. |
| `REFRESH_TOKEN` | Generated once by running the OAuth flow for scope `https://www.googleapis.com/auth/chromewebstore` with that client, signed in as the account that owns the item. The fregante repo documents a helper (`npx chrome-webstore-upload-keys`) that walks through it. |

Store those four as GitHub Actions secrets if you want a release workflow (`on: release` > `npm ci` > `npm run package:store` > upload). Never commit them. A refresh token from a consent screen left in "Testing" mode expires after 7 days, so publish the consent screen (no Google verification is needed for a single-user internal tool) or expect to regenerate it.

Google has also been rolling out a newer v2 of the API with service-account auth. Check the current Chrome Web Store API docs before building the workflow; the CLI above tracks whichever is current.
