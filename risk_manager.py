# risk_manager.py

class RiskManager:
    """
    Very simple risk manager.
    Controls capital, losses, and position sizing.
    """

    def __init__(self,
                 initial_capital: float,
                 max_risk_per_trade: float,
                 max_daily_drawdown: float,
                 max_consecutive_losses: int):

        # starting money
        self.initial_capital = initial_capital
        self.capital = initial_capital

        # risk rules
        self.max_risk_per_trade = max_risk_per_trade
        self.max_daily_drawdown = max_daily_drawdown
        self.max_consecutive_losses = max_consecutive_losses

        # tracking
        self.daily_start_capital = initial_capital
        self.current_day = None
        self.consecutive_losses = 0

    # -------------------------
    # Can we trade today?
    # -------------------------
    def allow_trade(self, date):

        # reset daily stats if new day
        if self.current_day != date.date():
            self.current_day = date.date()
            self.daily_start_capital = self.capital
            self.consecutive_losses = 0

        # daily drawdown check
        daily_loss = (self.daily_start_capital - self.capital) / self.daily_start_capital
        if daily_loss >= self.max_daily_drawdown:
            return False

        # consecutive loss check
        if self.consecutive_losses >= self.max_consecutive_losses:
            return False

        return True

    # -------------------------
    # Position sizing
    # -------------------------
    def position_size(self, price, atr):
        """
        Risk = fixed % of capital.
        Stop assumed at 1 ATR.
        """

        risk_amount = self.capital * self.max_risk_per_trade

        if atr <= 0:
            return 0

        qty = risk_amount / atr

        # convert to integer quantity
        return int(qty)

    # -------------------------
    # Update after trade
    # -------------------------
    def update_after_trade(self, pnl, date):

        self.capital += pnl

        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
