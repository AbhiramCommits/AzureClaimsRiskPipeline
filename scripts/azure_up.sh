#!/usr/bin/env bash
# Create the Azure resources. Terraform shows the plan and asks first.
# Needs an Azure sign-in (az login) and ARM_SUBSCRIPTION_ID.
# Add -var databricks=true or -var machine_learning=true for those workspaces.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../infra/terraform"
: "${ARM_SUBSCRIPTION_ID:?set the Azure subscription id}"
: "${ALERT_EMAIL:?set the address for budget alerts}"
terraform init -input=false
terraform apply -var "alert_email=$ALERT_EMAIL" -var "budget_start=$(date -u +%Y-%m-01T00:00:00Z)" "$@"
