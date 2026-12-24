output "resource_group" {
  value = azurerm_resource_group.this.name
}

output "storage_account" {
  value = azurerm_storage_account.lake.name
}

output "databricks_url" {
  value = one(azurerm_databricks_workspace.this[*].workspace_url)
}

output "ml_workspace" {
  value = one(azurerm_machine_learning_workspace.this[*].name)
}
