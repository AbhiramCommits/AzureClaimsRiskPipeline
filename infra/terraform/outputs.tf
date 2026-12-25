output "resource_group" {
  value = azurerm_resource_group.this.name
}

output "storage_account" {
  value = azurerm_storage_account.lake.name
}

output "ml_workspace" {
  value = one(azurerm_machine_learning_workspace.this[*].name)
}
