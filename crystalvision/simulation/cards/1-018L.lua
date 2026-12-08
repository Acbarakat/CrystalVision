-- Bahamut: Choose up to 2 Forwards opponent controls. Deal them 10000
-- damage. If they are put from the field into the Break Zone this turn,
-- remove them from the game instead.
local function resolve(ctx)
    local targets = ctx:choose_targets({
        kind = "forward",
        scope = "opponent",
        count = 2,
        up_to = true,
    })
    for _, target in ipairs(targets) do
        -- The replacement must exist before the break it replaces
        -- (CR 11.12.5.3); breaks are only checked after resolution.
        target:remove_instead_of_break_zone()
        target:deal_damage(10000)
    end
end

return {
    on_play = resolve,
}
