-- Laguna: EX BURST When Laguna enters the field, choose 1 Forward opponent
-- controls. Dull it. If you control [Card Name (Squall)], Freeze this Forward
-- also. / If you control [Card Name (Squall)], Laguna gains +2000 power.
local function dull_and_maybe_freeze(ctx)
    local target = ctx:choose_opponent_forward()
    if not target then return end
    target:dull()
    if ctx:controls_card_name("Squall") then target:freeze() end
end

return {
    power_grants = { { amount = 2000, scale = "self", control_name = "Squall" } },
    on_enter = dull_and_maybe_freeze,
    on_ex_burst = dull_and_maybe_freeze,
}
