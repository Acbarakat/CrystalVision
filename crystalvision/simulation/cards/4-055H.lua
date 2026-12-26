-- Kan-E-Senna (4-055H): If you control [Card Name (Raya-O-Senna)], Kan-E-Senna
-- gains +2000 power.
-- When Kan-E-Senna enters the field, if you control [Card Name (A-Ruhn-Senna)],
-- activate all the Backups you control.
return {
    power_grants = { { amount = 2000, scale = "self", control_name = "Raya-O-Senna" } },
    on_enter = function(ctx)
        if ctx:controls_card_name("A-Ruhn-Senna") then ctx:activate_backups() end
    end,
}
