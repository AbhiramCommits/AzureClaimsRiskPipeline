terraform {
  required_version = ">= 1.7"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
}

provider "azurerm" {
  features {
    # Azure ML adds a container registry to the group. Destroying the group must take it along.
    resource_group {
      prevent_deletion_if_contains_resources = false
    }
    machine_learning {
      purge_soft_deleted_workspace_on_destroy = true
    }
  }
}

data "azurerm_client_config" "current" {}

locals {
  tags = { project = "AzureClaimsRiskPipeline" }
}

resource "random_string" "suffix" {
  length  = 6
  upper   = false
  special = false
}

# Everything lives in this group, so deleting it removes everything.
resource "azurerm_resource_group" "this" {
  name     = "rg-claims-risk-${random_string.suffix.result}"
  location = var.location
  tags     = local.tags
}

resource "azurerm_consumption_budget_resource_group" "this" {
  name              = "claims-risk"
  resource_group_id = azurerm_resource_group.this.id
  amount            = var.budget_usd
  time_grain        = "Monthly"

  time_period {
    start_date = var.budget_start
  }

  dynamic "notification" {
    for_each = [50, 100]
    content {
      operator       = "GreaterThan"
      threshold      = notification.value
      contact_emails = [var.alert_email]
    }
  }
}

# The data lake. is_hns_enabled turns blob storage into ADLS Gen2.
resource "azurerm_storage_account" "lake" {
  name                            = "stclaims${random_string.suffix.result}"
  resource_group_name             = azurerm_resource_group.this.name
  location                        = azurerm_resource_group.this.location
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  is_hns_enabled                  = true
  allow_nested_items_to_be_public = false
  tags                            = local.tags
}

resource "azurerm_storage_container" "lake" {
  name               = "datalake"
  storage_account_id = azurerm_storage_account.lake.id
}

# Lets the signed-in user read and write the lake without an account key.
resource "azurerm_role_assignment" "lake" {
  scope                = azurerm_storage_account.lake.id
  role_definition_name = "Storage Blob Data Contributor"
  principal_id         = data.azurerm_client_config.current.object_id
}

resource "azurerm_application_insights" "ml" {
  count               = var.machine_learning ? 1 : 0
  name                = "appi-claims-${random_string.suffix.result}"
  resource_group_name = azurerm_resource_group.this.name
  location            = azurerm_resource_group.this.location
  application_type    = "web"
  tags                = local.tags

  lifecycle {
    ignore_changes = [workspace_id]
  }
}

resource "azurerm_key_vault" "ml" {
  count               = var.machine_learning ? 1 : 0
  name                = "kv-claims-${random_string.suffix.result}"
  resource_group_name = azurerm_resource_group.this.name
  location            = azurerm_resource_group.this.location
  tenant_id           = data.azurerm_client_config.current.tenant_id
  sku_name            = "standard"
  tags                = local.tags
}

# Azure ML cannot use an ADLS Gen2 account as its default storage.
resource "azurerm_storage_account" "ml" {
  count                           = var.machine_learning ? 1 : 0
  name                            = "stmlclaims${random_string.suffix.result}"
  resource_group_name             = azurerm_resource_group.this.name
  location                        = azurerm_resource_group.this.location
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  allow_nested_items_to_be_public = false
  tags                            = local.tags
}

resource "azurerm_machine_learning_workspace" "this" {
  count                         = var.machine_learning ? 1 : 0
  name                          = "mlw-claims-${random_string.suffix.result}"
  resource_group_name           = azurerm_resource_group.this.name
  location                      = azurerm_resource_group.this.location
  application_insights_id       = azurerm_application_insights.ml[0].id
  key_vault_id                  = azurerm_key_vault.ml[0].id
  storage_account_id            = azurerm_storage_account.ml[0].id
  public_network_access_enabled = true
  tags                          = local.tags

  identity {
    type = "SystemAssigned"
  }

  # Azure ML adds a registry with the first deployment. Without this, the next apply replaces the workspace.
  lifecycle {
    ignore_changes = [container_registry_id]
  }
}
