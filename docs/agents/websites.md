# Automated website requests

Apply these rules to web fetches and scripts that access websites. Exclude Git, GitHub CLI, package managers, Hugging Face Hub downloads, and the agent's own model traffic.

1. Fetch `/robots.txt` first for each origin. Follow the [rules for your user agent](https://www.rfc-editor.org/rfc/rfc9309.html#section-2.2).
2. If `robots.txt` returns 404 or 410, continue to the terms check. If you cannot retrieve it for another reason, stop unless the retry below succeeds.
3. Read the site's terms at an allowed URL. If you cannot access them, ask the user for a copy before proceeding.
4. Respect both the terms and the site's rate limits. Skip disallowed URLs, including redirect targets.

For any request, including `robots.txt`, stop on 401, 403, 429, or an access block. Never bypass a block through another domain or API.
The only exception is a 429 with a valid [Retry-After](https://www.rfc-editor.org/rfc/rfc9110.html#section-10.2.3) header. Wait as directed, retry once, and stop if it fails.
