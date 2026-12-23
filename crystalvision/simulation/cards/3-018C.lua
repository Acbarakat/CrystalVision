-- Vivi (3-018C): EX BURST When Vivi enters the field, choose 1 Forward
-- opponent controls. Deal it 5000 damage.
local function vivi(ctx)
    local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
    if target then target:deal_damage(5000) end
end
return { on_enter = vivi, on_ex_burst = vivi }
