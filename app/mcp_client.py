"""
MCP (Model Context Protocol) client for external data enrichment.

This module provides:
- MCP client for connecting to external data sources
- Customer history enrichment
- Mock MCP server simulation for demo purposes
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Optional
from dataclasses import dataclass

from .config import mcp_config


@dataclass
class CustomerHistory:
    """Customer transaction history data structure."""
    customer_id: str
    total_transactions: int
    fraud_count: int
    avg_transaction_amount: float
    last_transaction_time: Optional[str]
    risk_score: float
    account_age_days: int
    recent_chargebacks: int


class MockMCPServer:
    """
    Mock MCP server for demo purposes.
    Simulates external data sources like customer history APIs.
    """
    
    def __init__(self):
        self.customer_data = self._initialize_mock_data()
    
    def _initialize_mock_data(self) -> Dict[str, CustomerHistory]:
        """Initialize mock customer data for demo."""
        # Generate mock customer histories
        customers = {}
        for i in range(100):
            customer_id = f"CUST_{i:05d}"
            customers[customer_id] = CustomerHistory(
                customer_id=customer_id,
                total_transactions=50 + (i * 3) % 200,
                fraud_count=(i * 7) % 5,  # 0-4 fraud cases
                avg_transaction_amount=100.0 + (i * 11) % 500,
                last_transaction_time=f"2024-01-{(i % 28) + 1:02d} 10:30:00",
                risk_score=0.1 + (i * 13) % 80 / 100.0,  # 0.1 to 0.9
                account_age_days=30 + (i * 17) % 1000,
                recent_chargebacks=(i * 19) % 3
            )
        return customers
    
    def get_customer_history(self, transaction_id: str, amount: float) -> Optional[CustomerHistory]:
        """
        Get customer history based on transaction.
        In a real system, this would query an external API.
        """
        # Simulate API delay
        time.sleep(0.1)
        
        # Mock: Derive customer ID from transaction (in real system, this would come from transaction data)
        # Use transaction amount to hash to a customer
        customer_idx = int(amount) % 100
        customer_id = f"CUST_{customer_idx:05d}"
        
        return self.customer_data.get(customer_id)
    
    def get_merchant_risk_score(self, merchant_id: str) -> Optional[float]:
        """Get merchant risk score from external source."""
        time.sleep(0.05)
        # Mock: Return risk score based on merchant ID hash
        hash_val = hash(merchant_id) % 100
        return 0.1 + (hash_val / 100.0)
    
    def get_geographic_risk(self, location: str) -> Optional[Dict]:
        """Get geographic risk indicators."""
        time.sleep(0.05)
        # Mock: Return geographic risk data
        hash_val = hash(location) % 100
        return {
            "location": location,
            "risk_level": "HIGH" if hash_val > 70 else "MEDIUM" if hash_val > 40 else "LOW",
            "fraud_rate": hash_val / 100.0,
            "transaction_count": 100 + hash_val * 10
        }


class MCPClient:
    """
    MCP client for connecting to external data sources.
    Supports both real MCP servers and mock server for demo.
    """
    
    def __init__(self, use_mock: bool = True):
        """
        Initialize MCP client.
        
        Args:
            use_mock: If True, use mock server. If False, connect to real MCP server.
        """
        self.use_mock = use_mock or not mcp_config.enabled
        if self.use_mock:
            self.server = MockMCPServer()
        else:
            # In a real implementation, this would connect to an MCP server
            # For now, fall back to mock
            self.server = MockMCPServer()
    
    def enrich_transaction(
        self,
        transaction_features: Dict,
        transaction_id: Optional[str] = None
    ) -> Dict:
        """
        Enrich transaction with external data via MCP.
        
        Args:
            transaction_features: Transaction feature dictionary
            transaction_id: Optional transaction ID
        
        Returns:
            Dictionary with enriched data
        """
        if not mcp_config.enabled:
            return {}
        
        enriched = {}
        amount = transaction_features.get("Amount", 0)
        
        # Get customer history
        try:
            customer_history = self.server.get_customer_history(
                transaction_id or "UNKNOWN",
                amount
            )
            if customer_history:
                enriched["customer_history"] = {
                    "customer_id": customer_history.customer_id,
                    "total_transactions": customer_history.total_transactions,
                    "fraud_count": customer_history.fraud_count,
                    "fraud_rate": customer_history.fraud_count / max(customer_history.total_transactions, 1),
                    "avg_transaction_amount": customer_history.avg_transaction_amount,
                    "last_transaction_time": customer_history.last_transaction_time,
                    "customer_risk_score": customer_history.risk_score,
                    "account_age_days": customer_history.account_age_days,
                    "recent_chargebacks": customer_history.recent_chargebacks,
                }
        except Exception as e:
            # Log error but don't fail
            enriched["customer_history_error"] = str(e)
        
        # Get merchant risk (if merchant ID available)
        merchant_id = transaction_features.get("MerchantID")
        if merchant_id:
            try:
                merchant_risk = self.server.get_merchant_risk_score(str(merchant_id))
                if merchant_risk:
                    enriched["merchant_risk_score"] = merchant_risk
            except Exception as e:
                enriched["merchant_risk_error"] = str(e)
        
        # Get geographic risk (if location available)
        location = transaction_features.get("Location")
        if location:
            try:
                geo_risk = self.server.get_geographic_risk(str(location))
                if geo_risk:
                    enriched["geographic_risk"] = geo_risk
            except Exception as e:
                enriched["geographic_risk_error"] = str(e)
        
        return enriched
    
    def get_enrichment_summary(self, enriched_data: Dict) -> str:
        """
        Generate a human-readable summary of enriched data.
        
        Args:
            enriched_data: Dictionary from enrich_transaction
        
        Returns:
            Summary string
        """
        if not enriched_data:
            return "No external data available for this transaction."
        
        summary_parts = []
        
        if "customer_history" in enriched_data:
            ch = enriched_data["customer_history"]
            summary_parts.append("CUSTOMER HISTORY:")
            summary_parts.append(f"  - Customer ID: {ch.get('customer_id', 'N/A')}")
            summary_parts.append(f"  - Total Transactions: {ch.get('total_transactions', 0)}")
            summary_parts.append(f"  - Historical Fraud Cases: {ch.get('fraud_count', 0)}")
            summary_parts.append(f"  - Historical Fraud Rate: {ch.get('fraud_rate', 0):.2%}")
            summary_parts.append(f"  - Average Transaction Amount: ${ch.get('avg_transaction_amount', 0):.2f}")
            summary_parts.append(f"  - Customer Risk Score: {ch.get('customer_risk_score', 0):.2f}")
            summary_parts.append(f"  - Account Age: {ch.get('account_age_days', 0)} days")
            if ch.get('recent_chargebacks', 0) > 0:
                summary_parts.append(f"  - Recent Chargebacks: {ch.get('recent_chargebacks', 0)}")
        
        if "merchant_risk_score" in enriched_data:
            summary_parts.append(f"\nMERCHANT RISK: {enriched_data['merchant_risk_score']:.2f}")
        
        if "geographic_risk" in enriched_data:
            gr = enriched_data["geographic_risk"]
            summary_parts.append(f"\nGEOGRAPHIC RISK:")
            summary_parts.append(f"  - Location: {gr.get('location', 'N/A')}")
            summary_parts.append(f"  - Risk Level: {gr.get('risk_level', 'N/A')}")
            summary_parts.append(f"  - Area Fraud Rate: {gr.get('fraud_rate', 0):.2%}")
        
        return "\n".join(summary_parts)


# Global MCP client instance
_mcp_client: Optional[MCPClient] = None


def get_mcp_client() -> MCPClient:
    """Get or create global MCP client instance."""
    global _mcp_client
    if _mcp_client is None:
        _mcp_client = MCPClient(use_mock=True)  # Use mock for demo
    return _mcp_client
