#!/bin/bash
# Measures the response time of the read endpoints, 5 runs each.
# --compressed asks for gzip, the same way a browser and the iOS app do.

API=https://albaniasat-api.onrender.com

echo "Waking up the server ..."
curl -s -o /dev/null --compressed "$API/regions"
echo "Ready."
echo

for path in /regions /regions/geojson /patches/years \
            "/patches/geojson?year=2021&region_id=10" \
            "/patches/geojson?year=2021" \
            /classes /articles; do
  echo "--- $path"
  for i in 1 2 3 4 5; do
    curl -s -o /dev/null -w "  %{time_total} s\n" --compressed "$API$path"
  done
  echo
done