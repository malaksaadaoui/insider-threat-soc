/**
 * Phish360 — Content Script
 *
 * Injected into every page. Used by the background script to collect
 * page HTML via executeScript. No autonomous action taken.
 *
 * PRIVACY NOTICE:
 * - This script does NOT transmit any page data on its own.
 * - HTML collection only occurs when explicitly triggered by the
 *   background service worker after the user has enabled monitoring.
 * - Passwords, payment fields, and form inputs are not extracted.
 */

// Signal that the content script is loaded (used for health checks)
window.__phish360_ready = true;
