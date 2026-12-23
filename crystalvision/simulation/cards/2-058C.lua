-- White Mage (Backup): When White Mage enters the field, choose up to 2 Wind
-- Characters. Activate them.
return {
    on_enter = function(ctx)
        for _, target in ipairs(ctx:choose_targets({
            kind = "Character", element = "Wind", count = 2, up_to = true,
        })) do
            target:activate()
        end
    end,
}
