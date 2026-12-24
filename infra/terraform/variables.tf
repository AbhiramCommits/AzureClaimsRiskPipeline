variable "location" {
  type    = string
  default = "eastus2"
}

variable "alert_email" {
  description = "Gets the budget alerts."
  type        = string
}

variable "budget_usd" {
  type    = number
  default = 20
}

variable "budget_start" {
  description = "First day of the current month, for example 2027-01-01T00:00:00Z."
  type        = string
}

variable "databricks" {
  description = "Create the Databricks workspace. Clusters started in it cost money."
  type        = bool
  default     = false
}

variable "machine_learning" {
  description = "Create the Azure ML workspace. Endpoints deployed to it cost money."
  type        = bool
  default     = false
}
