# Runs without an Azure account.
mock_provider "azurerm" {
  mock_data "azurerm_client_config" {
    defaults = {
      tenant_id = "00000000-0000-0000-0000-000000000001"
      object_id = "00000000-0000-0000-0000-000000000002"
    }
  }
}

variables {
  alert_email  = "alerts@example.com"
  budget_start = "2027-01-01T00:00:00Z"
}

run "default_is_only_the_lake" {
  command = plan

  assert {
    condition     = azurerm_storage_account.lake.is_hns_enabled && !azurerm_storage_account.lake.allow_nested_items_to_be_public
    error_message = "The lake must be ADLS Gen2 without public access."
  }
  assert {
    condition     = length(azurerm_databricks_workspace.this) == 0 && length(azurerm_machine_learning_workspace.this) == 0
    error_message = "Compute workspaces must be opt-in."
  }
  assert {
    condition     = azurerm_consumption_budget_resource_group.this.amount == 20
    error_message = "The budget must default to 20 USD."
  }
}

run "compute_can_be_added" {
  command = plan
  variables {
    databricks       = true
    machine_learning = true
  }
  assert {
    condition     = length(azurerm_databricks_workspace.this) == 1 && length(azurerm_machine_learning_workspace.this) == 1
    error_message = "Both workspaces should be planned."
  }
}
