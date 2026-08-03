#!/bin/bash
# Delete the GCP VM to stop billing.
#
# Usage:
#   bash gcp/delete-vm.sh
#   VM_NAME=my-vm bash gcp/delete-vm.sh

set -euo pipefail

VM_NAME="${VM_NAME:-flexi-lora-train}"
ZONE="${ZONE:-us-central1-a}"

echo "Deleting VM: $VM_NAME in $ZONE"
gcloud compute instances delete "$VM_NAME" --zone="$ZONE" --quiet

echo "VM deleted. Billing stopped."
