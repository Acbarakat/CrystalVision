-- Seifer: When Seifer blocks or is blocked, choose up to 2 Forwards. Deal them
-- 3000 damage.
local function strike(ctx)
    for _, target in ipairs(ctx:choose_targets({
        kind = "Forward", count = 2, up_to = true,
    })) do
        target:deal_damage(3000)
    end
end
return { on_block = strike, on_blocked = strike }
