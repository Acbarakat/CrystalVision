-- Amaterasu (12-002H): Choose 1 auto-ability. Cancel its effect. If that
-- auto-ability triggered from a Forward, deal that Forward 8000 damage.
-- BLOCKED (not scripted): "If that auto-ability triggered from a Forward,
-- deal that Forward 8000 damage." (needs ctx:cancel_stack_ability to return
-- the cancelled ability's source)
return {
    on_play = function(ctx) ctx:cancel_stack_ability({ auto = true }) end,
}
