#!/usr/bin/env bash
# Delete everything scripts/azure_up.sh created, including the data in the lake.
# It also deletes what Azure ML added to the group: machines, endpoints and a container registry.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../infra/terraform"
terraform destroy -var alert_email=unused@example.com -var budget_start=2027-01-01T00:00:00Z "$@"
left="$(terraform state list | wc -l | tr -d ' ')"
echo "resources left in the Terraform state: $left"
[ "$left" -eq 0 ]
