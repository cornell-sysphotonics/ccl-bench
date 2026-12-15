# Decode Trace

The compressed XProf trace is split into two files
to comply with GitHub's individual file size limit.

Reconstruct the original trace using:

    cat decode.json.gz.part-* > decode.json.gz

Verify the reconstructed trace using:

    gzip -t decode.json.gz

No profiling data was removed during splitting.
