/**
 * Phish360 — Default sensitive-domain list.
 *
 * These sites are skipped by default: personal messaging / social, and
 * work / productivity tools. The list is only a starting point — users can
 * edit it in Settings → Sensitive Sites.
 *
 * Matching rule: an entry also covers its subdomains, e.g. "whatsapp.com"
 * matches "web.whatsapp.com". A leading dot or wildcard is not required.
 */

export const SENSITIVE_CATEGORIES = {
  "Personal messaging & social": [
    "whatsapp.com",
    "messenger.com",
    "m.me",
    "telegram.org",
    "t.me",
    "signal.org",
    "discord.com",
    "discord.gg",
    "snapchat.com",
    "wechat.com",
    "viber.com",
    "line.me",
    "instagram.com",
    "facebook.com",
    "x.com",
    "twitter.com",
    "linkedin.com",
    "reddit.com",
  ],

  "Work & productivity": [
    "slack.com",
    "teams.microsoft.com",
    "teams.live.com",
    "zoom.us",
    "webex.com",
    "meet.google.com",
    "chat.google.com",
    "mail.google.com",
    "docs.google.com",
    "drive.google.com",
    "sheets.google.com",
    "slides.google.com",
    "outlook.com",
    "outlook.office.com",
    "office.com",
    "sharepoint.com",
    "notion.so",
    "atlassian.net",
    "jira.com",
    "asana.com",
    "trello.com",
    "monday.com",
    "clickup.com",
    "linear.app",
    "basecamp.com",
    "airtable.com",
    "salesforce.com",
    "workday.com",
    "servicenow.com",
    "miro.com",
    "figma.com",
  ],
};

/** Flat list of all default sensitive domains. */
export const DEFAULT_SENSITIVE_DOMAINS =
  Object.values(SENSITIVE_CATEGORIES).flat();

/**
 * Built-in trusted domains that are never alerted on.
 *
 * The detector is overconfident on large authenticated web apps: login/inbox
 * screens with long structured URLs score ~0.99 as "phishing" even though they
 * are legitimate. Raising the alert threshold cannot fix that (the score itself
 * is high), so well-known legitimate brands are allow-listed instead — the same
 * approach real phishing detectors use.
 *
 * Matching is boundary-safe (see domainMatches), so "blackboard.com" also
 * trusts "esprit.blackboard.com" but never "blackboard.com.evil.com".
 */
export const DEFAULT_TRUSTED_DOMAINS = [
  // Local development / loopback
  "localhost",
  "127.0.0.1",

  // Microsoft account, mail and work suite
  "microsoft.com",
  "cloud.microsoft",        // new Outlook web (outlook.cloud.microsoft)
  "microsoftonline.com",
  "office.com",
  "office365.com",
  "outlook.com",
  "live.com",
  "sharepoint.com",

  // Education & learning platforms
  "blackboard.com",
  "instructure.com",
  "moodle.com",
  "moodle.org",
  "edx.org",
  "coursera.org",

  // Major reference / developer sites
  "google.com",
  "github.com",
  "wikipedia.org",
  "kaggle.com",
  "netcraft.com",
  "youtube.com",
  "python.org",
  "mozilla.org",
];

/**
 * True when `hostname` is the entry itself or one of its subdomains.
 * Matching is exact on the boundary, so "notwhatsapp.com" does NOT match
 * "whatsapp.com".
 */
export function domainMatches(hostname, entry) {
  const h = String(hostname || "").toLowerCase();
  const e = String(entry || "").toLowerCase().trim().replace(/^\./, "");
  if (!h || !e) return false;
  return h === e || h.endsWith("." + e);
}
