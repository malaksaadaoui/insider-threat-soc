"""Plain-language meaning of every model input (used to explain the model's `top_feature`, never to invent reasoning).

`top_feature` is the input whose reconstruction error (normalised by the module's training error scale) was the largest for that
event: it says WHAT the model found most unexpected, not WHY. 'heure' = the event's time of day."""

FEATURE_TEXT = {
    # authentication
    "activity_Logon": "whether the event is a logon (vs logoff)",
    "logon_rank": "rank of this logon within the day (1st, 2nd, 3rd+)",
    "logoff_rank_causal": "rank of this logoff within the day",
    "is_new_user_pc_pair": "first time this user logs on to this PC",
    "pc_changed_from_prev_event": "PC differs from the user's previous event",
    "alert_ratio": "how far the logon/logoff time is from the user's usual time for that rank (1 = unusual-time threshold)",
    "is_unusual_time": "logon/logoff time beyond the unusual-time threshold of the hour profile",
    "gap_prev_log1p_scaled": "time since the user's previous event",
    "has_prev_event": "the user has an earlier event",
    "t_since_day_first_log1p_scaled": "time since the user's first event of the day",
    "session_log1p_scaled": "length of the session closed by this logoff",
    "orphan_logoff": "logoff with no open session (no matching logon) on that PC",
    "logon_while_open": "logon while a session was already open on that PC",
    "n_prev30d_log1p": "number of the user's events of this kind in the previous 30 days",
    # email
    "is_send": "e-mail sent (vs received/viewed)",
    "n_recipients_log1p_scaled": "number of recipients",
    "n_external_log1p_scaled": "number of external recipients",
    "external_ratio": "share of external recipients",
    "has_external": "at least one external recipient",
    "n_ext_domains_log1p_scaled": "number of distinct external domains",
    "n_bcc_log1p_scaled": "number of BCC recipients",
    "has_bcc": "uses BCC",
    "n_attachments_log1p_scaled": "number of attachments",
    "has_attachment": "has attachments",
    "size_log1p_scaled": "e-mail size",
    "is_large": "e-mail of 1 MB or more",
    "n_novel_recipients_log1p_scaled": "recipients never e-mailed/seen before by this user",
    "n_novel_external_log1p_scaled": "external recipients never seen before by this user",
    "has_novel_recipient": "at least one never-seen recipient",
    "novel_ratio": "share of never-seen recipients",
    # device
    "gap_log": "time since the user's previous device event",
    "session_log": "duration of the removable-device session (connect -> disconnect)",
    "is_primary_pc": "event on the user's usual PC",
    "first_time_pc": "first device event of this user on this PC",
    "ft_n_paths": "number of folders/files listed on the device at connect",
    "is_connect": "device connect (vs disconnect)",
    # file
    "gap_prev_log1p": "time since the user's previous file event",
    "events_so_far_log1p": "number of earlier file events this day",
    "t_since_day_first_log1p": "time since the user's first file event of the day",
    "to_removable_media": "file written/copied TO removable media",
    "from_removable_media": "file read/copied FROM removable media",
    "has_previous_user_event": "the user has an earlier file event",
    "is_new_pc_for_user": "first file activity of this user on this PC",
    "is_new_path_for_user": "first time this user touches this exact file path",
    "act_2": "activity = file copy", "act_3": "activity = file delete", "act_4": "activity = file open", "act_5": "activity = file write",
    "ext_2": "extension .doc", "ext_3": "extension .exe", "ext_4": "extension .jpg", "ext_5": "extension .pdf", "ext_6": "extension .txt",
    "ext_7": "extension .zip",
    "shape_2": "path shape: one folder level", "shape_3": "path shape: folder named after the user", "shape_4": "path shape: drive root",
    # http (one token = user x day x domain category x request type)
    "n_log1p": "number of web requests in this (day, category, type) group",
    "n_new_domain_log1p": "number of domains never visited before by this user",
    "n_domains_log1p": "number of distinct domains",
    "cat_cloud_storage": "domain category: cloud storage / file transfer",
    "cat_job_search": "domain category: job search",
    "cat_other": "domain category: other",
    "act_download": "request type: download", "act_upload": "request type: upload", "act_visit": "request type: visit",
    "heure": "time of day of the event",
}


def describe(feature: str) -> str:
    if feature in FEATURE_TEXT:
        return FEATURE_TEXT[feature]
    if feature.endswith("_day_log1p"):
        return f"daily count of {feature[:-len('_day_log1p')].replace('_', ' ')}"
    if feature.endswith("_vs30d"):
        return f"daily count of {feature[:-len('_vs30d')].replace('_', ' ')} compared with the user's average of the previous 30 days"
    return feature


# CERT r6.2 insider-threat scenario catalogue (the reference scenarios the model was evaluated on). Hypotheses only.
CERT_SCENARIOS = {
    "S1_data_exfiltration_leak": "User who did not previously use removable drives or work after hours starts logging in after hours, "
                                 "uses a removable drive, and uploads data to a leak site (e.g. wikileaks.org); leaves soon after.",
    "S2_job_search_data_theft": "User browses job-search sites and solicits employment from a competitor; before leaving, uses a "
                                "thumb drive at markedly higher rates to take data.",
    "S3_disgruntled_admin_sabotage": "System administrator becomes disgruntled, downloads a keylogger, uses a thumb drive to transfer "
                                     "it to a supervisor's machine, then logs in as the supervisor and sends an alarming mass e-mail.",
    "S4_credential_misuse_email_exfil": "User logs on to another user's machine, searches for interesting files and e-mails them to a "
                                        "personal/home address, with increasing frequency.",
    "S5_cloud_upload_after_layoffs": "Employee(s) affected by layoffs upload documents to cloud storage (e.g. Dropbox) for personal gain.",
    "none": "No insider scenario is supported by the evidence.",
    "unclear": "Evidence is anomalous but does not match a known scenario.",
}
