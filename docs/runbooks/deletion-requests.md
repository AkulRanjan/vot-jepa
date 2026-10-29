# Runbook: a user asks for their data to be deleted

1. Confirm the request comes from the user (the product's account flow; never by phone alone).
2. `POST /users/{user_id}/deletion` on the consent service (port 8030). It:
   - revokes every consent the user has, first, so a live call stops recording at its next turn;
   - deletes their raw audio (`var/user_audio/<consent_id>/`) and their events;
   - writes a ledger entry: an HMAC of the user id (never the id), the consent ids, and the counts deleted.
3. Check the response: `audio_files_deleted` and `events_deleted`. A user with no data gets an entry with zeros.
4. `GET /deletion-ledger` lists every entry. The monthly retrain excludes every consent id in it (Phase 5), and
   every retrain starts from the base checkpoint, so the user's data leaves the weights at the next release.
5. Known gap (docs/decisions/0003): a turn whose save started just before step 2 can still write one file. Run the
   request again after the user's last call has ended; it is idempotent.
6. Keep `VA_LEDGER_KEY` in the secrets manager. Losing it means new entries can no longer be matched to old ones;
   leaking it makes the hashes guessable for known ids.
