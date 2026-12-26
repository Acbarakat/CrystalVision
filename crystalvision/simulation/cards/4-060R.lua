-- Shara (4-060R): EX BURST When Shara enters the field, choose 1 Forward
-- opponent controls. Deal it 3000 damage. If you control [Card Name (Ritz)],
-- deal it 6000 damage instead.
local function shoot(ctx)
    local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
    if not target then return end
    target:deal_damage(ctx:controls_card_name("Ritz") and 6000 or 3000)
end

return {
    on_enter = shoot,
    on_ex_burst = shoot,
}
