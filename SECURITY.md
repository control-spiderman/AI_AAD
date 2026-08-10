# Security and clinical data

Do not open a public issue containing an ECG report, patient identifier, clinical screenshot, access token, or private endpoint.

The hosted demonstration accepts only de-identified inputs. The application does not create a database, deletes the uploaded PDF cache file after each inference request, and configures generated cache artifacts for removal after 60 seconds. Users must also follow the hosting provider's data-handling terms.

Report software vulnerabilities privately to `tian102@sjtu.edu.cn` with the subject `TAAD-ECG security report`. Do not include clinical data in the report.
