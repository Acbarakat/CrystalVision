-- Semblance of a Lion: When Semblance of a Lion blocks or is blocked, choose 1
-- Forward. Deal it 2000 damage.
local function strike(ctx)
    local target = ctx:choose_target({ kind = "Forward" })
    if target then target:deal_damage(2000) end
end
return { on_block = strike, on_blocked = strike }
