-- Fallacious Wanderer: When Fallacious Wanderer enters the field, choose up to
-- 2 Wind Characters you control. Activate them.
return {
    on_enter = function(ctx)
        for _, target in ipairs(ctx:choose_targets({
            kind = "Character", scope = "mine", element = "Wind",
            count = 2, up_to = true,
        })) do
            target:activate()
        end
    end,
}
